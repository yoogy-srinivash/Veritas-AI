"""Phase A6.5: Train & evaluate lightweight synthetic-image classifiers on frozen CLIP
embeddings (bias-controlled multi-view training) vs frozen UniversalFakeDetect on fresh
seen and completely UNSEEN GenImage generator families (`test` and `cal` locked).
"""

from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.preprocess import build_ufd_image_transform, load_rgb_image
from src.evaluation.metrics import compute_binary_metrics
from src.models.classifiers import FeatureFusionMLP, save_fusion_checkpoint
from src.models.clip_backbone import FrozenCLIPBackbone
from src.models.ufd_detector import UniversalFakeDetectHead


def _jpeg_qf(img: Image.Image, qf: int) -> Image.Image:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=qf)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def _bias_augment_view(img: Image.Image, idx: int) -> Image.Image:
    """Deterministic compression + min-side harmonization to defeat PNG/size shortcuts."""
    w, h = img.size
    if min(w, h) < 256 or (idx % 3 == 0):
        scale = 256.0 / min(w, h)
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)
    qf = 96 if idx % 2 == 0 else 75
    return _jpeg_qf(img, qf)


def _extract_ufd_space_features(
    paths: list[Path],
    backbone: FrozenCLIPBackbone,
    transform: Any,
    batch_size: int = 32,
    pil_fn: Callable[[Image.Image, int], Image.Image] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract both raw unnormalized and L2-normalized 768-d CLIP features."""
    n = len(paths)
    raw_all = np.zeros((n, 768), dtype=np.float32)
    norm_all = np.zeros((n, 768), dtype=np.float32)

    if backbone.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for start in tqdm(range(0, n, batch_size), desc="CLIP_Syn", leave=False):
        end = min(n, start + batch_size)
        tensors = []
        for offset, p in enumerate(paths[start:end]):
            im = load_rgb_image(p)
            if pil_fn is not None:
                im = pil_fn(im, start + offset)
            tensors.append(transform(im))
        bt = torch.stack(tensors)
        r_t, n_t = backbone.encode_image_tensors(bt)
        raw_all[start:end] = r_t.cpu().numpy()
        norm_all[start:end] = n_t.cpu().numpy()

    if backbone.device.type == "cuda":
        torch.cuda.synchronize()
        peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        peak_res_mb = 0.0
    elapsed = round(time.perf_counter() - t0, 3)
    return raw_all, norm_all, {"num_images": n, "elapsed_sec": elapsed, "peak_reserved_mb": peak_res_mb}


def run_a6_synthetic_experiment(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    img_root = Path(cfg["resolved_paths"]["data_processed"]) / "genimage_a6_v2"
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Strictly load ONLY train, val_seen, val_unseen! Keep cal, test_seen, test_unseen LOCKED!
    tr_df = load_frozen_manifest(manifests_dir / "genimage_a6_train_v2.csv").reset_index(drop=True)
    vs_df = load_frozen_manifest(manifests_dir / "genimage_a6_val_seen_v2.csv").reset_index(drop=True)
    vu_df = load_frozen_manifest(manifests_dir / "genimage_a6_val_unseen_v2.csv").reset_index(drop=True)

    backbone = FrozenCLIPBackbone(
        model_id=cfg["models"]["clip"]["backbone_id"],
        device=device,
        cache_dir=root / cfg["paths"]["hf_cache"],
        use_fp16=bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True)),
        local_files_only=True,
    )
    ufd_head = UniversalFakeDetectHead.from_pretrained(root / cfg["models"]["ufd"]["local_weights_path"], device=device)
    ufd_tf = build_ufd_image_transform()

    feat_cache = cache_dir / "genimage_a6_v2_dev_features.npz"
    if feat_cache.exists():
        d = np.load(feat_cache, allow_pickle=False)
        feats = {k: d[k] for k in d.files}
        timing_meta = {"loaded_from_cache": True}
    else:
        tr_paths = [img_root / p for p in tr_df["image_path"].astype(str)]
        vs_paths = [img_root / p for p in vs_df["image_path"].astype(str)]
        vu_paths = [img_root / p for p in vu_df["image_path"].astype(str)]

        tr_raw, tr_norm, t_tr1 = _extract_ufd_space_features(tr_paths, backbone, ufd_tf)
        tr_aug_raw, tr_aug_norm, t_tr2 = _extract_ufd_space_features(tr_paths, backbone, ufd_tf, pil_fn=_bias_augment_view)

        feats = {
            "tr_raw": tr_raw, "tr_norm": tr_norm,
            "tr_aug_raw": tr_aug_raw, "tr_aug_norm": tr_aug_norm,
        }
        timing_meta = {"train_raw": t_tr1, "train_bias_aug": t_tr2}

        cond_fns = {
            "raw": None,
            "qf96": lambda im, _: _jpeg_qf(im, 96),
            "qf70": lambda im, _: _jpeg_qf(im, 70),
            "resize224": lambda im, _: im.resize((224, 224), Image.Resampling.BICUBIC),
            "blur1": lambda im, _: im.filter(ImageFilter.GaussianBlur(radius=1.0)),
        }
        for cname, cfn in cond_fns.items():
            rs, ns, ts = _extract_ufd_space_features(vs_paths, backbone, ufd_tf, pil_fn=cfn)
            ru, nu, tu = _extract_ufd_space_features(vu_paths, backbone, ufd_tf, pil_fn=cfn)
            feats[f"vs_{cname}_raw"] = rs
            feats[f"vs_{cname}_norm"] = ns
            feats[f"vu_{cname}_raw"] = ru
            feats[f"vu_{cname}_norm"] = nu
            timing_meta[f"val_{cname}"] = {"seen": ts, "unseen": tu}

        np.savez(feat_cache, **feats)

    y_tr = tr_df["image_origin_label"].astype(np.int64).to_numpy()
    g_tr = tr_df["generator_family"].astype(str).to_numpy()
    y_vs = vs_df["image_origin_label"].astype(np.int64).to_numpy()
    g_vs = vs_df["generator_family"].astype(str).to_numpy()
    y_vu = vu_df["image_origin_label"].astype(np.int64).to_numpy()
    g_vu = vu_df["generator_family"].astype(str).to_numpy()

    # Combine raw + bias-controlled multi-view training features cleanly
    X_tr_2v_raw = np.concatenate([feats["tr_raw"], feats["tr_aug_raw"]], axis=0)
    X_tr_2v_norm = np.concatenate([feats["tr_norm"], feats["tr_aug_norm"]], axis=0)
    y_tr_2v = np.concatenate([y_tr, y_tr], axis=0)
    g_tr_2v = np.concatenate([g_tr, g_tr], axis=0)

    # 1. Group-aware (by generator family!) C selection for Linear LR on Raw vs Norm CLIP
    sgkf = StratifiedGroupKFold(n_splits=len(np.unique(g_tr)))

    def _fit_syn_lr(X_tr_v: np.ndarray, ckpt_name: str) -> tuple[Pipeline, float]:
        best_c, best_auc = 0.05, -1.0
        for c in (0.005, 0.01, 0.05, 0.1, 0.5, 1.0):
            aucs = []
            for ti, vi in sgkf.split(X_tr_v, y_tr_2v, g_tr_2v):
                p = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c, random_state=42))])
                p.fit(X_tr_v[ti], y_tr_2v[ti])
                aucs.append(compute_binary_metrics(y_tr_2v[vi], p.predict_proba(X_tr_v[vi])[:, 1])["roc_auc"])
            m_auc = float(np.mean(aucs))
            if m_auc > best_auc:
                best_auc, best_c = m_auc, c
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=best_c, random_state=42))])
        pipe.fit(X_tr_v, y_tr_2v)
        joblib.dump(pipe, ckpt_dir / ckpt_name)
        return pipe, best_c

    lr_raw, c_raw = _fit_syn_lr(X_tr_2v_raw, "a6_syn_linear_raw_clip.joblib")
    lr_norm, c_norm = _fit_syn_lr(X_tr_2v_norm, "a6_syn_linear_norm_clip.joblib")

    # 2. Compact Regularized MLP (768 -> 128 -> 1) on Normalized CLIP across 3 seeds
    # Select best epoch strictly on val_seen qf96 balanced accuracy / macro_f1 (never touch val_unseen during selection!)
    best_mlp_f1, best_mlp_bundle = -1.0, None
    for seed in (42, 123, 777):
        torch.manual_seed(seed)
        np.random.seed(seed)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_2v_norm).astype(np.float32)
        X_vs_s = sc.transform(feats["vs_qf96_norm"]).astype(np.float32)

        mdl = FeatureFusionMLP(input_dim=768, hidden_dims=(128,), dropout=0.45).to(device)
        crit = nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(mdl.parameters(), lr=3e-4, weight_decay=2e-2)
        loader = DataLoader(TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr_2v, dtype=torch.float32)), batch_size=64, shuffle=True)
        X_vs_t = torch.tensor(X_vs_s, dtype=torch.float32, device=device)

        best_ep_f1, best_ep_state = -1.0, {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        for ep in range(1, 26):
            mdl.train()
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = crit(mdl(bx), by)
                loss.backward()
                opt.step()
            mdl.eval()
            with torch.no_grad():
                f1 = compute_binary_metrics(y_vs, mdl.predict_proba(X_vs_t).cpu().numpy())["macro_f1"]
            if f1 > best_ep_f1:
                best_ep_f1 = f1
                best_ep_state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        mdl.load_state_dict({k: v.to(device) for k, v in best_ep_state.items()})
        mdl.eval()
        if best_ep_f1 > best_mlp_f1:
            best_mlp_f1 = best_ep_f1
            best_mlp_bundle = (mdl, sc, seed)

    assert best_mlp_bundle is not None
    syn_mlp, syn_sc, syn_seed = best_mlp_bundle
    save_fusion_checkpoint(
        syn_mlp,
        ckpt_dir / "a6_syn_mlp_128_norm_clip.pt",
        metadata={"phase": "A6.5_synthetic", "seed": syn_seed, "standardized": True, "scaler_mean": syn_sc.mean_.tolist(), "scaler_scale": syn_sc.scale_.tolist()},
    )

    # 3. Comprehensive Evaluation across val_seen & val_unseen + 5 transformation conditions + per-generator
    def _predict_probs(model_key: str, split_prefix: str, cond: str) -> np.ndarray:
        raw_x = feats[f"{split_prefix}_{cond}_raw"]
        norm_x = feats[f"{split_prefix}_{cond}_norm"]
        if model_key == "Frozen_UniversalFakeDetect":
            with torch.no_grad():
                return ufd_head.predict_proba(torch.tensor(raw_x, dtype=torch.float32, device=device)).cpu().numpy()
        if model_key == "A6_Syn_Linear_RawCLIP":
            return lr_raw.predict_proba(raw_x)[:, 1]
        if model_key == "A6_Syn_Linear_NormCLIP":
            return lr_norm.predict_proba(norm_x)[:, 1]
        X_s = syn_sc.transform(norm_x).astype(np.float32)
        with torch.no_grad():
            return syn_mlp.predict_proba(torch.tensor(X_s, dtype=torch.float32, device=device)).cpu().numpy()

    model_keys = (
        "Frozen_UniversalFakeDetect",
        "A6_Syn_Linear_RawCLIP",
        "A6_Syn_Linear_NormCLIP",
        "A6_Syn_MLP_128_NormCLIP",
    )
    comp_rows: list[dict[str, Any]] = []
    per_gen_rows: list[dict[str, Any]] = []
    detailed: dict[str, Any] = {}

    for mkey in model_keys:
        detailed[mkey] = {}
        for split_label, prefix, yt, gt in [
            ("val_seen", "vs", y_vs, g_vs),
            ("val_unseen", "vu", y_vu, g_vu),
        ]:
            detailed[mkey][split_label] = {}
            for cond in ("raw", "qf96", "qf70", "resize224", "blur1"):
                probs = _predict_probs(mkey, prefix, cond)
                met = compute_binary_metrics(yt, probs)
                detailed[mkey][split_label][cond] = met
                comp_rows.append(
                    {
                        "model": mkey,
                        "split": split_label,
                        "condition": cond,
                        "n_samples": met["n_samples"],
                        "accuracy": met["accuracy"],
                        "balanced_accuracy": met["balanced_accuracy"],
                        "macro_f1": met["macro_f1"],
                        "roc_auc": met["roc_auc"],
                        "pr_auc": met["pr_auc"],
                        "natural_specificity": met["per_class"]["0_orig"]["recall"],
                        "synthetic_recall": met["per_class"]["1_manipulated"]["recall"],
                    }
                )
            # Per-generator on QF96 (bias-controlled!) and raw
            for cond in ("raw", "qf96"):
                probs = _predict_probs(mkey, prefix, cond)
                for gen in sorted(np.unique(gt).tolist()):
                    gm = gt == gen
                    mg = compute_binary_metrics(yt[gm], probs[gm])
                    per_gen_rows.append(
                        {
                            "model": mkey,
                            "split": split_label,
                            "condition": cond,
                            "generator": gen,
                            "support": int(gm.sum()),
                            "accuracy": mg["accuracy"],
                            "balanced_accuracy": mg["balanced_accuracy"],
                            "macro_f1": mg["macro_f1"],
                            "roc_auc": mg["roc_auc"],
                            "natural_specificity": mg["per_class"]["0_orig"]["recall"],
                            "synthetic_recall": mg["per_class"]["1_manipulated"]["recall"],
                        }
                    )

    pd.DataFrame(comp_rows).to_csv(reports_dir / "a6_synthetic_detector_comparison.csv", index=False, encoding="utf-8")
    pd.DataFrame(per_gen_rows).to_csv(reports_dir / "a6_synthetic_per_generator.csv", index=False, encoding="utf-8")

    # Select best synthetic detector strictly on dev performance (val_unseen_qf96 + val_seen_qf96 macro_f1)
    best_syn = max(
        model_keys,
        key=lambda k: (
            detailed[k]["val_unseen"]["qf96"]["macro_f1"] + detailed[k]["val_seen"]["qf96"]["macro_f1"],
            detailed[k]["val_unseen"]["qf96"]["roc_auc"],
        ),
    )

    report = {
        "selected_synthetic_candidate": best_syn,
        "hyperparams": {"c_raw": c_raw, "c_norm": c_norm, "mlp_seed": syn_seed},
        "timing_meta": timing_meta,
        "locked_partitions_untouched": ["genimage_a6_cal_v2.csv", "genimage_a6_test_seen_v2.csv", "genimage_a6_test_unseen_v2.csv"],
        "models": detailed,
    }
    with open(reports_dir / "a6_synthetic_detector_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "selected_synthetic_candidate": best_syn,
        "val_seen_qf96": {
            k: {m: detailed[k]["val_seen"]["qf96"][m] for m in ("balanced_accuracy", "macro_f1", "roc_auc")}
            for k in model_keys
        },
        "val_unseen_qf96": {
            k: {m: detailed[k]["val_unseen"]["qf96"][m] for m in ("balanced_accuracy", "macro_f1", "roc_auc")}
            for k in model_keys
        },
        "val_unseen_raw": {
            k: {m: detailed[k]["val_unseen"]["raw"][m] for m in ("balanced_accuracy", "macro_f1", "roc_auc")}
            for k in model_keys
        },
    }


if __name__ == "__main__":
    print("A6_SYNTHETIC_DONE:", json.dumps(run_a6_synthetic_experiment(load_config())))
