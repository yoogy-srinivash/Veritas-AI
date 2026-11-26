"""Phase A2 Smoke Test: end-to-end data, GPU CLIP extraction, small-batch overfitting, and checkpoint round-trip."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest, verify_manifest_checksums
from src.data.preprocess import build_multimodal_image_transform, load_rgb_image, normalize_caption
from src.data.schema import SUPPORTED_DGM4_CATEGORIES
from src.models.classifiers import (
    FeatureFusionMLP,
    build_fusion_features,
    load_fusion_checkpoint,
    save_fusion_checkpoint,
)
from src.models.clip_backbone import FrozenCLIPBackbone


def run_smoke_test(cfg: dict[str, Any], per_category: int = 25) -> dict[str, Any]:
    """Run Phase A2 smoke diagnostics on ~225 group-diverse training samples (25 x 9 categories)."""
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen manifest checksums
    meta_path = manifests_dir / "manifest_metadata_v1.json"
    checksums = verify_manifest_checksums(meta_path)
    if not all(checksums.values()):
        raise RuntimeError(f"Frozen manifest checksum verification failed: {checksums}")

    with open(meta_path, "r", encoding="utf-8") as f:
        manifest_meta = json.load(f)
    img_root = root / manifest_meta["image_root_relative"]
    train_df = load_frozen_manifest(manifests_dir / "dgm4_train_dgm4_v1.csv")

    # 2. Sample ~225 group-diverse training rows covering all 9 categories
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    used_groups: set[str] = set()
    picked_parts: list[pd.DataFrame] = []
    for cat in SUPPORTED_DGM4_CATEGORIES:
        sub = train_df[train_df["manipulation_category"] == cat]
        sub = sub[~sub["content_group_id"].isin(used_groups)]
        n_pick = min(per_category, len(sub))
        chosen_idx = rng.choice(len(sub), size=n_pick, replace=False)
        chosen = sub.iloc[sorted(chosen_idx)]
        used_groups.update(chosen["content_group_id"].tolist())
        picked_parts.append(chosen)

    smoke_df = pd.concat(picked_parts, ignore_index=True)
    assert len(smoke_df) == per_category * len(SUPPORTED_DGM4_CATEGORIES)

    # 3. Extract CLIP embeddings on RTX 4050 GPU (FP16, BS=32)
    cache_dirs = configure_local_caches(cfg)
    backbone = FrozenCLIPBackbone(
        model_id=cfg["models"]["clip"]["backbone_id"],
        device="cuda" if torch.cuda.is_available() else "cpu",
        cache_dir=cache_dirs["hf_cache"],
        use_fp16=bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True)),
    )
    trainable_clip_params = sum(p.numel() for p in backbone.model.parameters() if p.requires_grad)
    assert trainable_clip_params == 0, "CLIP backbone must remain completely frozen."

    transform = build_multimodal_image_transform("clip_crop")
    bs = 32
    img_embs = []
    txt_embs = []
    for start in range(0, len(smoke_df), bs):
        batch = smoke_df.iloc[start : start + bs]
        tensors = torch.stack([transform(load_rgb_image(img_root / p)) for p in batch["image_path"]])
        caps = [normalize_caption(c) for c in batch["caption"].tolist()]
        _, inorm = backbone.encode_image_tensors(tensors)
        _, tnorm = backbone.encode_texts(caps)
        img_embs.append(inorm.cpu().numpy())
        txt_embs.append(tnorm.cpu().numpy())

    img_arr = np.concatenate(img_embs, axis=0)
    txt_arr = np.concatenate(txt_embs, axis=0)
    assert img_arr.shape == (len(smoke_df), 768)
    assert txt_arr.shape == (len(smoke_df), 768)
    assert np.isfinite(img_arr).all() and np.isfinite(txt_arr).all()
    assert np.allclose(np.linalg.norm(img_arr, axis=1), 1.0, atol=1e-3)
    assert np.allclose(np.linalg.norm(txt_arr, axis=1), 1.0, atol=1e-3)

    # 4. Small-batch overfitting diagnostic on 32 balanced non-conflicting samples (16 orig vs 16 manipulated)
    orig_rows = smoke_df[smoke_df["overall_manipulation_label"] == 0].index[:16].to_numpy()
    fake_rows = smoke_df[smoke_df["overall_manipulation_label"] == 1].index[:16].to_numpy()
    overfit_idx = np.concatenate([orig_rows, fake_rows])

    X_full = build_fusion_features(img_arr, txt_arr)
    y_full = smoke_df["overall_manipulation_label"].astype(np.float32).to_numpy()

    device = backbone.device
    X_ov = torch.tensor(X_full[overfit_idx], dtype=torch.float32, device=device)
    y_ov = torch.tensor(y_full[overfit_idx], dtype=torch.float32, device=device)

    torch.manual_seed(42)
    model = FeatureFusionMLP(input_dim=3073, hidden_dims=(256, 64), dropout=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    criterion = nn.BCEWithLogitsLoss()

    losses = []
    model.train()
    for _ in range(150):
        opt.zero_grad()
        logits = model(X_ov)
        loss = criterion(logits, y_ov)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        probs_before_save = model.predict_proba(X_ov).cpu().numpy()
    overfit_acc = float(np.mean((probs_before_save >= 0.5).astype(np.float32) == y_ov.cpu().numpy()))

    # 5. Checkpoint save and deterministic reload test
    smoke_ckpt = ckpt_dir / "smoke_test_mlp.pt"
    save_fusion_checkpoint(model, smoke_ckpt, metadata={"purpose": "phase_a2_smoke_test"})
    reloaded, payload = load_fusion_checkpoint(smoke_ckpt, device=device)
    with torch.no_grad():
        probs_after_load = reloaded.predict_proba(X_ov).cpu().numpy()
    max_reload_diff = float(np.max(np.abs(probs_before_save - probs_after_load)))

    report = {
        "manifest_checksums_verified": all(checksums.values()),
        "smoke_samples": len(smoke_df),
        "categories_covered": len(smoke_df["manipulation_category"].unique()),
        "unique_content_groups": int(smoke_df["content_group_id"].nunique()),
        "device": str(device),
        "trainable_clip_params": trainable_clip_params,
        "image_embedding_shape": list(img_arr.shape),
        "text_embedding_shape": list(txt_arr.shape),
        "image_norm_min_max": [round(float(np.linalg.norm(img_arr, axis=1).min()), 5), round(float(np.linalg.norm(img_arr, axis=1).max()), 5)],
        "text_norm_min_max": [round(float(np.linalg.norm(txt_arr, axis=1).min()), 5), round(float(np.linalg.norm(txt_arr, axis=1).max()), 5)],
        "overfit_batch_size": int(len(overfit_idx)),
        "overfit_initial_loss": round(losses[0], 5),
        "overfit_final_loss": round(losses[-1], 5),
        "overfit_accuracy": round(overfit_acc, 4),
        "checkpoint_class_mapping": payload["class_mapping"],
        "checkpoint_reload_max_prob_diff": round(max_reload_diff, 8),
        "smoke_pass": bool(overfit_acc >= 0.99 and max_reload_diff < 1e-6 and trainable_clip_params == 0),
    }
    with open(reports_dir / "smoke_test_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    res = run_smoke_test(load_config())
    print("SMOKE_TEST_DONE:", json.dumps(res))
