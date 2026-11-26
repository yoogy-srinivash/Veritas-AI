"""Full eligible-training CLIP embedding extraction with reuse of compatible pilot embeddings."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.embeddings import compute_cache_key, load_cached_embeddings
from src.data.preprocess import build_multimodal_image_transform, load_rgb_image, normalize_caption
from src.models.clip_backbone import FrozenCLIPBackbone


def extract_full_eligible_embeddings(cfg: dict[str, Any], batch_size: int = 32) -> dict[str, Any]:
    """Extract and cache frozen CLIP ViT-L/14 (clip_crop, FP16) embeddings for all eligible train records.

    Reuses compatible vectors from the Phase A2 ``pilot_train_v1`` ``clip_crop`` cache by ``sample_id``.
    Does NOT touch ``pilot_cal_reserved_v1`` or ``dgm4_test_dgm4_v1``.
    """
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    emb_cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    emb_cache_dir.mkdir(parents=True, exist_ok=True)

    with open(manifests_dir / "manifest_metadata_v1.json", "r", encoding="utf-8") as f:
        dgm4_meta = json.load(f)
    with open(manifests_dir / "eligibility_metadata_v1.json", "r", encoding="utf-8") as f:
        elig_meta = json.load(f)
    with open(reports_dir / "embedding_cache_manifest.json", "r", encoding="utf-8") as f:
        pilot_caches = json.load(f)["caches"]

    img_root = root / dgm4_meta["image_root_relative"]
    elig_df = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_v1.csv")
    elig_sha = elig_meta["file_sha256"]["dgm4_eligible_train_v1.csv"]

    model_id = cfg["models"]["clip"]["backbone_id"]
    use_fp16 = bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True))
    precision = "fp16" if (use_fp16 and torch.cuda.is_available()) else "fp32"
    cache_key = compute_cache_key(
        manifest_sha256=elig_sha,
        model_id=model_id,
        preprocess_variant="clip_crop",
        normalization="l2_normalized",
        precision=precision,
    )
    npz_path = emb_cache_dir / f"dgm4_eligible_train_v1_clip_crop_{cache_key}.npz"
    meta_path = emb_cache_dir / f"dgm4_eligible_train_v1_clip_crop_{cache_key}.json"
    expected_ids = elig_df["sample_id"].astype(str).tolist()

    if npz_path.exists() and meta_path.exists():
        _ = load_cached_embeddings(npz_path, expected_sample_ids=expected_ids)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["loaded_from_cache"] = True
        return meta

    # Load compatible pilot clip_crop cache for reuse
    pilot_clip_entry = next(
        c for c in pilot_caches if c["split_tag"] == "pilot_train_v1" and c["preprocess_variant"] == "clip_crop"
    )
    pilot_cache = load_cached_embeddings(pilot_clip_entry["npz_path"])
    pilot_idx_by_id = {str(sid): i for i, sid in enumerate(pilot_cache["sample_ids"].tolist())}

    n = len(elig_df)
    img_norm_all = np.zeros((n, 768), dtype=np.float32)
    txt_norm_all = np.zeros((n, 768), dtype=np.float32)

    reused_indices: list[int] = []
    missing_indices: list[int] = []
    for i, sid in enumerate(expected_ids):
        if sid in pilot_idx_by_id:
            pi = pilot_idx_by_id[sid]
            img_norm_all[i] = pilot_cache["image_embeds_norm"][pi]
            txt_norm_all[i] = pilot_cache["text_embeds_norm"][pi]
            reused_indices.append(i)
        else:
            missing_indices.append(i)

    cache_dirs = configure_local_caches(cfg)
    backbone = FrozenCLIPBackbone(
        model_id=model_id,
        device="cuda" if torch.cuda.is_available() else "cpu",
        cache_dir=cache_dirs["hf_cache"],
        use_fp16=use_fp16,
    )
    trainable_params = sum(p.numel() for p in backbone.model.parameters() if p.requires_grad)
    assert trainable_params == 0

    if backbone.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    transform = build_multimodal_image_transform("clip_crop")
    t_start = time.perf_counter()
    for start in tqdm(range(0, len(missing_indices), batch_size), desc="CLIP[eligible_train/clip_crop]"):
        batch_idxs = missing_indices[start : start + batch_size]
        sub = elig_df.iloc[batch_idxs]
        tensors = torch.stack([transform(load_rgb_image(img_root / p)) for p in sub["image_path"].astype(str)])
        caps = [normalize_caption(c) for c in sub["caption"].tolist()]
        _, inorm = backbone.encode_image_tensors(tensors)
        _, tnorm = backbone.encode_texts(caps)
        img_norm_all[batch_idxs] = inorm.cpu().numpy()
        txt_norm_all[batch_idxs] = tnorm.cpu().numpy()

    if backbone.device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0
    elapsed = time.perf_counter() - t_start

    # Integrity checks
    assert np.isfinite(img_norm_all).all() and np.isfinite(txt_norm_all).all()
    assert np.all(np.linalg.norm(img_norm_all, axis=1) >= 0.99)
    assert np.all(np.linalg.norm(txt_norm_all, axis=1) >= 0.99)

    np.savez(
        npz_path,
        sample_ids=np.asarray(expected_ids, dtype=str),
        image_embeds_norm=img_norm_all,
        text_embeds_norm=txt_norm_all,
        overall_labels=elig_df["overall_manipulation_label"].astype(np.int64).to_numpy(),
        visual_labels=elig_df["visual_manipulation_label"].astype(np.int64).to_numpy(),
        textual_labels=elig_df["textual_manipulation_label"].astype(np.int64).to_numpy(),
        categories=np.asarray(elig_df["manipulation_category"].astype(str).tolist(), dtype=str),
        oof_group_ids=np.asarray(elig_df["oof_group_id"].astype(str).tolist(), dtype=str),
    )

    val_clip_entry = next(
        c for c in pilot_caches if c["split_tag"] == "dgm4_val_v1" and c["preprocess_variant"] == "clip_crop"
    )

    meta = {
        "split_tag": "dgm4_eligible_train_v1",
        "cache_key": cache_key,
        "npz_path": str(npz_path),
        "manifest_sha256": elig_sha,
        "model_id": model_id,
        "preprocess_variant": "clip_crop",
        "normalization": "l2_normalized",
        "precision": precision,
        "batch_size": batch_size,
        "num_samples": n,
        "reused_from_pilot_count": len(reused_indices),
        "newly_extracted_count": len(missing_indices),
        "trainable_clip_params": trainable_params,
        "elapsed_sec": round(elapsed, 3),
        "newly_extracted_samples_per_sec": round(len(missing_indices) / elapsed, 2) if elapsed > 0 else 0.0,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "loaded_from_cache": False,
        "val_cache_reused": val_clip_entry["npz_path"],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(reports_dir / "full_embedding_cache_manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Verify reload
    _ = load_cached_embeddings(npz_path, expected_sample_ids=expected_ids)
    return meta


if __name__ == "__main__":
    print("FULL_EMBEDDINGS_DONE:", json.dumps(extract_full_eligible_embeddings(load_config())))
