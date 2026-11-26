"""Phase A6.2: Frozen CLIP ViT-L/14 spatial 4x4 patch representations, bbox-supervised
Multiple-Instance Learning (MIL) head, and A/B/C comparison on DGM4 dev (9,779 -> 2,250).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256
from src.data.embeddings import load_cached_embeddings
from src.data.preprocess import build_multimodal_image_transform, load_rgb_image
from src.evaluation.metrics import compute_binary_metrics
from src.models.clip_backbone import FrozenCLIPBackbone


def map_bbox_to_pad_square_4x4_targets(
    bbox_xyxy: list[float],
    width: int,
    height: int,
    y_vis: int,
    size: int = 224,
) -> tuple[np.ndarray, np.ndarray]:
    """Map raw image bbox into pad_square 4x4 grid (cell size 56x56 px).

    Returns:
      valid_mask: (16,) float32 in {0, 1} (1 if cell intersects real non-pad image area)
      patch_targets: (16,) float32 (-1.0 = ignore in patch loss, 0.0 = pristine, 1.0 = manipulated)
    """
    valid_mask = np.zeros((4, 4), dtype=np.float32)
    patch_targets = np.full((4, 4), -1.0, dtype=np.float32)
    if width <= 0 or height <= 0:
        valid_mask[:] = 1.0
        return valid_mask.reshape(-1), patch_targets.reshape(-1)

    scale = size / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    ox = (size - new_w) // 2
    oy = (size - new_h) // 2
    img_x1, img_y1, img_x2, img_y2 = float(ox), float(oy), float(ox + new_w), float(oy + new_h)

    has_box = len(bbox_xyxy) == 4
    if has_box:
        bx1 = ox + float(bbox_xyxy[0]) * scale
        by1 = oy + float(bbox_xyxy[1]) * scale
        bx2 = ox + float(bbox_xyxy[2]) * scale
        by2 = oy + float(bbox_xyxy[3]) * scale
        box_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    else:
        bx1 = by1 = bx2 = by2 = box_area = 0.0

    cell = size / 4.0  # 56.0
    for r in range(4):
        for c in range(4):
            cx1, cy1, cx2, cy2 = c * cell, r * cell, (c + 1) * cell, (r + 1) * cell
            ix1, iy1 = max(cx1, img_x1), max(cy1, img_y1)
            ix2, iy2 = min(cx2, img_x2), min(cy2, img_y2)
            inter_img = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter_img / (cell * cell) >= 0.10:
                valid_mask[r, c] = 1.0

            if y_vis == 0:
                if valid_mask[r, c] == 1.0:
                    patch_targets[r, c] = 0.0
            elif y_vis == 1 and has_box and box_area > 0.0:
                bix1, biy1 = max(cx1, bx1), max(cy1, by1)
                bix2, biy2 = min(cx2, bx2), min(cy2, by2)
                inter_box = max(0.0, bix2 - bix1) * max(0.0, biy2 - biy1)
                # Cell overlaps manipulated box meaningfully (>12% of cell or >15% of box)
                if (inter_box / (cell * cell) >= 0.12) or (inter_box / box_area >= 0.15):
                    patch_targets[r, c] = 1.0
                elif valid_mask[r, c] == 1.0 and inter_box == 0.0:
                    patch_targets[r, c] = 0.0

    return valid_mask.reshape(-1), patch_targets.reshape(-1)


class PatchMILHead(nn.Module):
    """Lightweight attention + max-pooling MIL classifier over 4x4 CLIP spatial patches."""

    def __init__(self, patch_dim: int = 1024, hidden_dim: int = 128, dropout: float = 0.35) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.patch_clf = nn.Linear(hidden_dim, 1)
        self.attn = nn.Linear(hidden_dim, 1)
        self.bag_clf = nn.Linear(hidden_dim, 1)

    def forward(
        self, patches: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (image_logit (B,), patch_logits (B, 16), pooled_repr (B, hidden_dim))."""
        h = self.proj(patches)  # (B, 16, D)
        p_logits = self.patch_clf(h).squeeze(-1)  # (B, 16)
        neg_inf = torch.finfo(p_logits.dtype).min
        masked_p = p_logits.masked_fill(valid_mask <= 0.0, -1e4)
        # Smooth noisy-max + attention-pooled bag logit
        lse_logit = torch.logsumexp(masked_p, dim=-1) - torch.log(valid_mask.sum(dim=-1).clamp(min=1.0)) * 0.5
        a_logits = self.attn(h).squeeze(-1).masked_fill(valid_mask <= 0.0, -1e4 if h.dtype == torch.float16 else -1e9)
        a_weights = torch.softmax(a_logits, dim=-1).unsqueeze(-1)
        pooled = torch.sum(h * a_weights, dim=1)  # (B, hidden_dim)
        img_logit = 0.5 * masked_p.max(dim=-1).values + 0.5 * self.bag_clf(pooled).squeeze(-1)
        return img_logit, p_logits, pooled


def extract_or_load_4x4_patches(
    df: pd.DataFrame,
    dgm4_root: Path,
    backbone: FrozenCLIPBackbone,
    cache_path: Path,
    split_tag: str,
    batch_size: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract compact 4x4 pooled CLIP vision post-LN patch features (N, 16, 1024) in fp16."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = cache_path.with_suffix(".json")
    expected_ids = df["sample_id"].astype(str).tolist()
    if cache_path.exists() and meta_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            if d["sample_ids"].tolist() == expected_ids:
                return d["patches_4x4"], json.loads(meta_path.read_text(encoding="utf-8"))

    transform = build_multimodal_image_transform("pad_square")
    n = len(df)
    patches_out = np.zeros((n, 16, 1024), dtype=np.float16)
    img_paths = df["image_path"].astype(str).tolist()
    vision = backbone.model.vision_model
    dtype = torch.float16 if backbone.use_fp16 else torch.float32

    if backbone.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in tqdm(range(0, n, batch_size), desc=f"CLIP_4x4[{split_tag}]", leave=False):
            end = min(n, start + batch_size)
            imgs = torch.stack([transform(load_rgb_image(dgm4_root / p)) for p in img_paths[start:end]])
            pv = imgs.to(device=backbone.device, dtype=dtype)
            vout = vision(pixel_values=pv)
            # Exclude CLS token -> (B, 256, 1024), apply post_layernorm, reshape to (B, 1024, 16, 16), pool to (B, 1024, 4, 4)
            tok = vision.post_layernorm(vout.last_hidden_state[:, 1:, :])
            b = tok.shape[0]
            grid = tok.transpose(1, 2).reshape(b, 1024, 16, 16)
            pooled = F.avg_pool2d(grid, kernel_size=4, stride=4)  # (B, 1024, 4, 4)
            flat = pooled.flatten(2).transpose(1, 2)  # (B, 16, 1024)
            patches_out[start:end] = flat.detach().cpu().to(torch.float16).numpy()

    if backbone.device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        peak_alloc_mb, peak_res_mb = 0.0, 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    np.savez(cache_path, sample_ids=np.asarray(expected_ids, dtype=str), patches_4x4=patches_out)
    meta = {
        "cache_path": str(cache_path),
        "size_mb": round(cache_path.stat().st_size / 1e6, 2),
        "num_samples": n,
        "shape": [n, 16, 1024],
        "elapsed_sec": elapsed,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return patches_out, meta


def _pool_valid_mean_max(patches_fp16: np.ndarray, valid_masks: np.ndarray) -> np.ndarray:
    p = patches_fp16.astype(np.float32)  # (N, 16, 1024)
    m = valid_masks[..., None]  # (N, 16, 1)
    mean_p = (p * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1.0)
    p_masked = np.where(m > 0.0, p, -1e4)
    max_p = p_masked.max(axis=1)
    # L2 normalize each 1024-d half for numerical stability
    mean_p /= np.maximum(np.linalg.norm(mean_p, axis=1, keepdims=True), 1e-6)
    max_p /= np.maximum(np.linalg.norm(max_p, axis=1, keepdims=True), 1e-6)
    return np.concatenate([mean_p, max_p], axis=1).astype(np.float32)


def run_local_patch_dev_experiment(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare A (Global), B (Local 4x4 Mean+Max & BBox-MIL), and C (Global+Local) on 9,779 -> 2,250."""
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    dgm4_root = Path(cfg["resolved_paths"]["data_processed"]) / "dgm4_subset"
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_df = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_v1.csv").reset_index(drop=True)
    va_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv").reset_index(drop=True)
    ann = json.loads((manifests_dir / "dgm4_30k_annotations_v2.json").read_text(encoding="utf-8"))
    tr_ann, va_ann = ann["train_30k"], ann["val_diagnostic"]

    # Load global clip_crop cached embeddings
    tr_glob = load_cached_embeddings(sorted(cache_dir.glob("dgm4_eligible_train_v1_clip_crop_*.npz"))[0], tr_df["sample_id"].astype(str).tolist())
    va_glob = load_cached_embeddings(sorted(cache_dir.glob("dgm4_val_v1_clip_crop_*.npz"))[0], va_df["sample_id"].astype(str).tolist())

    backbone = FrozenCLIPBackbone(
        model_id=cfg["models"]["clip"]["backbone_id"],
        device=device,
        cache_dir=root / cfg["paths"]["hf_cache"],
        use_fp16=bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True)),
        local_files_only=True,
    )

    tr_p4, tr_p4_meta = extract_or_load_4x4_patches(tr_df, dgm4_root, backbone, cache_dir / "dgm4_v1_train_pad_4x4.npz", "train_v1")
    va_p4, va_p4_meta = extract_or_load_4x4_patches(va_df, dgm4_root, backbone, cache_dir / "dgm4_val_pad_4x4.npz", "val_v1")

    # Compute valid pad_square cell masks & training-only bbox patch targets (val uses valid_mask ONLY, zero boxes!)
    tr_valid = np.zeros((len(tr_df), 16), dtype=np.float32)
    tr_ptarg = np.full((len(tr_df), 16), -1.0, dtype=np.float32)
    for i, row in enumerate(tr_df.itertuples(index=False)):
        meta = tr_ann[str(row.sample_id)]
        vm, pt = map_bbox_to_pad_square_4x4_targets(
            meta["fake_image_box"], int(meta["width"] or 0), int(meta["height"] or 0), int(row.visual_manipulation_label)
        )
        tr_valid[i], tr_ptarg[i] = vm, pt

    va_valid = np.zeros((len(va_df), 16), dtype=np.float32)
    va_offcenter_mask = np.zeros(len(va_df), dtype=bool)
    for i, row in enumerate(va_df.itertuples(index=False)):
        meta = va_ann[str(row.sample_id)]
        # Only width/height (real image resolution, NOT bbox) used to compute valid cell mask at inference!
        vm, _ = map_bbox_to_pad_square_4x4_targets([], int(meta["width"] or 0), int(meta["height"] or 0), 0)
        va_valid[i] = vm
        va_offcenter_mask[i] = (len(meta["fake_image_box"]) == 4 and float(meta["bbox_center_crop_retention"]) < 0.5)

    X_tr_g = tr_glob["image_embeds_norm"]
    X_va_g = va_glob["image_embeds_norm"]
    y_tr_vis = tr_glob["visual_labels"].astype(np.int64)
    y_va_vis = va_glob["visual_labels"].astype(np.int64)
    y_tr_all = tr_glob["overall_labels"].astype(np.int64)
    y_va_all = va_glob["overall_labels"].astype(np.int64)
    va_cats = va_glob["categories"].astype(str)
    groups_tr = tr_df["oof_group_id"].astype(str).to_numpy()

    X_tr_loc = _pool_valid_mean_max(tr_p4, tr_valid)
    X_va_loc = _pool_valid_mean_max(va_p4, va_valid)
    X_tr_comb = np.concatenate([X_tr_g, X_tr_loc], axis=1)
    X_va_comb = np.concatenate([X_va_g, X_va_loc], axis=1)

    def _eval_vis_model(probs_vis: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        m_vis = compute_binary_metrics(y_va_vis, probs_vis)
        preds = (probs_vis >= 0.5).astype(np.int64)
        fs_mask = np.isin(va_cats, ["face_swap", "face_swap&text_swap", "face_swap&text_attribute"])
        fa_mask = np.isin(va_cats, ["face_attribute", "face_attribute&text_swap", "face_attribute&text_attribute"])
        prist_mask = y_va_vis == 0
        return {
            "visual_metrics": m_vis,
            "face_swap_recall": round(float(np.mean(preds[fs_mask] == 1)), 4),
            "face_attribute_recall": round(float(np.mean(preds[fa_mask] == 1)), 4),
            "pristine_visual_specificity": round(float(np.mean(preds[prist_mask] == 0)), 4),
            "off_center_vis_recall": round(float(np.mean(preds[va_offcenter_mask] == 1)), 4) if va_offcenter_mask.any() else None,
            "off_center_support": int(va_offcenter_mask.sum()),
            **(extra or {}),
        }

    def _fit_lr_grid(X_tr: np.ndarray, y_t: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, float, float]:
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_t)
        cwd = {0: float(cw[0]), 1: float(cw[1])}
        sgkf = StratifiedGroupKFold(n_splits=5)
        best_c, best_cv = 0.05, -1.0
        for c in (0.005, 0.01, 0.05, 0.1, 0.5):
            scs = []
            for ti, vi in sgkf.split(X_tr, y_t, groups_tr):
                p = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c, class_weight=cwd, random_state=42))])
                p.fit(X_tr[ti], y_t[ti])
                scs.append(compute_binary_metrics(y_t[vi], p.predict_proba(X_tr[vi])[:, 1])["macro_f1"])
            if float(np.mean(scs)) > best_cv:
                best_cv, best_c = float(np.mean(scs)), c
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=best_c, class_weight=cwd, random_state=42))])
        pipe.fit(X_tr, y_t)
        return pipe.predict_proba(X_va)[:, 1], best_c, round(best_cv, 4)

    # A: Global projected 768-d CLIP
    p_a_vis, c_a, cv_a = _fit_lr_grid(X_tr_g, y_tr_vis, X_va_g)
    p_a_all, _, _ = _fit_lr_grid(X_tr_g, y_tr_all, X_va_g)

    # B1: Local 4x4 Mean+Max Pooled LR (2,048-d)
    p_b1_vis, c_b1, cv_b1 = _fit_lr_grid(X_tr_loc, y_tr_vis, X_va_loc)
    p_b1_all, _, _ = _fit_lr_grid(X_tr_loc, y_tr_all, X_va_loc)

    # B2: BBox-supervised Patch-MIL head
    torch.manual_seed(42)
    mil = PatchMILHead(patch_dim=1024, hidden_dim=128, dropout=0.35).to(device)
    cw_vis = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_vis)
    pos_w = torch.tensor([float(cw_vis[1] / cw_vis[0])], dtype=torch.float32, device=device)
    img_crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(mil.parameters(), lr=3e-4, weight_decay=1e-2)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(tr_p4.astype(np.float32)),
            torch.tensor(tr_valid),
            torch.tensor(tr_ptarg),
            torch.tensor(y_tr_vis, dtype=torch.float32),
        ),
        batch_size=64,
        shuffle=True,
    )
    va_p4_t = torch.tensor(va_p4.astype(np.float32), device=device)
    va_vm_t = torch.tensor(va_valid, device=device)

    best_mil_auc, best_ep, no_imp = -1.0, 0, 0
    best_mil_state = {k: v.detach().cpu().clone() for k, v in mil.state_dict().items()}
    t0 = time.perf_counter()
    for ep in range(1, 26):
        mil.train()
        for bx, bvm, bpt, by in loader:
            bx, bvm, bpt, by = bx.to(device), bvm.to(device), bpt.to(device), by.to(device)
            opt.zero_grad()
            img_lgt, p_lgt, _ = mil(bx, bvm)
            loss_img = img_crit(img_lgt, by)
            # BBox patch supervision on non-ignored cells
            mask_sup = bpt >= 0.0
            if mask_sup.any():
                loss_patch = F.binary_cross_entropy_with_logits(p_lgt[mask_sup], bpt[mask_sup])
                loss = loss_img + 0.5 * loss_patch
            else:
                loss = loss_img
            loss.backward()
            opt.step()

        mil.eval()
        with torch.no_grad():
            va_lgt, _, _ = mil(va_p4_t, va_vm_t)
            va_probs = torch.sigmoid(va_lgt).cpu().numpy()
        auc = compute_binary_metrics(y_va_vis, va_probs)["roc_auc"]
        if auc > best_mil_auc:
            best_mil_auc, best_ep, no_imp = auc, ep, 0
            best_mil_state = {k: v.detach().cpu().clone() for k, v in mil.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 5:
                break
    mil_tr_sec = round(time.perf_counter() - t0, 3)
    mil.load_state_dict({k: v.to(device) for k, v in best_mil_state.items()})
    mil.eval()
    with torch.no_grad():
        va_lgt, _, _ = mil(va_p4_t, va_vm_t)
        p_b2_vis = torch.sigmoid(va_lgt).cpu().numpy()

    # C: Combined Global 768 + Local Mean+Max 2,048 (2,816-d)
    p_c_vis, c_c, cv_c = _fit_lr_grid(X_tr_comb, y_tr_vis, X_va_comb)
    p_c_all, _, _ = _fit_lr_grid(X_tr_comb, y_tr_all, X_va_comb)

    # Save dev B2 MIL checkpoint cleanly as research artifact
    torch.save({"model_state_dict": best_mil_state, "best_epoch": best_ep, "dev_n": len(tr_df)}, ckpt_dir / "a6_dev_patch_mil_128.pt")

    report = {
        "dev_train_n": len(tr_df),
        "val_n": len(va_df),
        "patch_cache_meta": {"train": tr_p4_meta, "val": va_p4_meta},
        "visual_manipulation_comparison": {
            "A_global_clip_768": _eval_vis_model(p_a_vis, {"selected_C": c_a, "cv_f1": cv_a}),
            "B1_local_4x4_meanmax_2048": _eval_vis_model(p_b1_vis, {"selected_C": c_b1, "cv_f1": cv_b1}),
            "B2_local_4x4_bbox_mil_128": _eval_vis_model(p_b2_vis, {"best_epoch": best_ep, "train_sec": mil_tr_sec}),
            "C_combined_global_plus_local_2816": _eval_vis_model(p_c_vis, {"selected_C": c_c, "cv_f1": cv_c}),
        },
        "overall_manipulation_image_only_comparison": {
            "A_global_clip_768": compute_binary_metrics(y_va_all, p_a_all),
            "B1_local_4x4_meanmax_2048": compute_binary_metrics(y_va_all, p_b1_all),
            "C_combined_global_plus_local_2816": compute_binary_metrics(y_va_all, p_c_all),
        },
    }
    with open(reports_dir / "a6_local_patch_experiment_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "vis_auc": {k: v["visual_metrics"]["roc_auc"] for k, v in report["visual_manipulation_comparison"].items()},
        "vis_f1": {k: v["visual_metrics"]["macro_f1"] for k, v in report["visual_manipulation_comparison"].items()},
        "face_swap_rec": {k: v["face_swap_recall"] for k, v in report["visual_manipulation_comparison"].items()},
        "overall_auc": {k: v["roc_auc"] for k, v in report["overall_manipulation_image_only_comparison"].items()},
    }


if __name__ == "__main__":
    print("A6_LOCAL_PATCH_DONE:", json.dumps(run_local_patch_dev_experiment(load_config())))
