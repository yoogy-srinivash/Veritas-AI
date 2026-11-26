"""Versioned frozen CLIP embedding extraction and caching on D: drive."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data.preprocess import build_multimodal_image_transform, load_rgb_image, normalize_caption
from src.models.clip_backbone import FrozenCLIPBackbone


def compute_cache_key(
    manifest_sha256: str,
    model_id: str,
    preprocess_variant: str,
    normalization: str = "l2_normalized",
    precision: str = "fp16",
) -> str:
    """Create a deterministic version hash invalidating stale caches on any config change."""
    raw = f"{manifest_sha256}|{model_id}|{preprocess_variant}|{normalization}|{precision}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def extract_and_cache_clip_embeddings(
    df: pd.DataFrame,
    image_root: Path,
    backbone: FrozenCLIPBackbone,
    cache_dir: Path,
    split_tag: str,
    manifest_sha256: str,
    preprocess_variant: str = "clip_crop",
    batch_size: int = 32,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract frozen CLIP image/text embeddings on GPU and save a versioned NPZ + JSON cache.

    Never shuffles image and text arrays independently; verifies exact sample-ID alignment.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    precision = "fp16" if backbone.use_fp16 else "fp32"
    cache_key = compute_cache_key(
        manifest_sha256=manifest_sha256,
        model_id=backbone.model_id,
        preprocess_variant=preprocess_variant,
        normalization="l2_normalized",
        precision=precision,
    )
    npz_path = cache_dir / f"{split_tag}_{preprocess_variant}_{cache_key}.npz"
    meta_path = cache_dir / f"{split_tag}_{preprocess_variant}_{cache_key}.json"

    expected_ids = df["sample_id"].astype(str).tolist()
    if npz_path.exists() and meta_path.exists():
        loaded = load_cached_embeddings(npz_path, expected_sample_ids=expected_ids)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["loaded_from_cache"] = True
        return loaded, meta

    transform = build_multimodal_image_transform(preprocess_variant)
    n = len(df)
    img_norm_all = np.zeros((n, 768), dtype=np.float32)
    txt_norm_all = np.zeros((n, 768), dtype=np.float32)

    if backbone.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    image_paths = df["image_path"].astype(str).tolist()
    captions = [normalize_caption(c) for c in df["caption"].tolist()]

    for start in tqdm(range(0, n, batch_size), desc=f"CLIP[{split_tag}/{preprocess_variant}]", leave=False):
        end = min(n, start + batch_size)
        tensors = torch.stack([transform(load_rgb_image(image_root / p)) for p in image_paths[start:end]])
        _, img_norm = backbone.encode_image_tensors(tensors)
        _, txt_norm = backbone.encode_texts(captions[start:end])
        img_norm_all[start:end] = img_norm.cpu().numpy()
        txt_norm_all[start:end] = txt_norm.cpu().numpy()

    if backbone.device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0

    elapsed_sec = time.perf_counter() - t_start

    # Integrity checks before writing cache
    if not (np.isfinite(img_norm_all).all() and np.isfinite(txt_norm_all).all()):
        raise ValueError("Non-finite embeddings detected during extraction.")
    img_norms = np.linalg.norm(img_norm_all, axis=1)
    txt_norms = np.linalg.norm(txt_norm_all, axis=1)
    if np.any(img_norms < 0.99) or np.any(txt_norms < 0.99):
        raise ValueError("Zero or unnormalized embeddings detected.")

    sample_ids_arr = np.asarray(expected_ids, dtype=str)

    def _safe_label_arr(col_name: str) -> np.ndarray:
        if col_name not in df.columns:
            return np.asarray([UNKNOWN] * len(df), dtype=str)
        vals = df[col_name].astype(str).tolist()
        if all(v in {"0", "1"} for v in vals):
            return np.asarray([int(v) for v in vals], dtype=np.int64)
        return np.asarray(vals, dtype=str)

    overall_arr = _safe_label_arr("overall_manipulation_label")
    visual_arr = _safe_label_arr("visual_manipulation_label")
    textual_arr = _safe_label_arr("textual_manipulation_label")
    consistency_arr = _safe_label_arr("image_text_consistency_label")
    cats_arr = np.asarray(df["manipulation_category"].astype(str).tolist(), dtype=str)

    np.savez(
        npz_path,
        sample_ids=sample_ids_arr,
        image_embeds_norm=img_norm_all,
        text_embeds_norm=txt_norm_all,
        overall_labels=overall_arr,
        visual_labels=visual_arr,
        textual_labels=textual_arr,
        consistency_labels=consistency_arr,
        categories=cats_arr,
    )

    meta = {
        "split_tag": split_tag,
        "cache_key": cache_key,
        "npz_path": str(npz_path),
        "manifest_sha256": manifest_sha256,
        "model_id": backbone.model_id,
        "preprocess_variant": preprocess_variant,
        "normalization": "l2_normalized",
        "precision": precision,
        "batch_size": batch_size,
        "num_samples": n,
        "embedding_dim": 768,
        "elapsed_sec": round(elapsed_sec, 3),
        "samples_per_sec": round(n / elapsed_sec, 2) if elapsed_sec > 0 else 0.0,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "loaded_from_cache": False,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    data = load_cached_embeddings(npz_path, expected_sample_ids=expected_ids)
    return data, meta


def load_cached_embeddings(
    npz_path: str | Path,
    expected_sample_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Reload cached embeddings and assert strict sample-ID ordering and finite values."""
    with np.load(npz_path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}

    ids = out["sample_ids"].tolist()
    if expected_sample_ids is not None and ids != list(expected_sample_ids):
        raise ValueError(
            f"Cache sample_id mismatch in {npz_path}: expected {len(expected_sample_ids)} IDs matching manifest order."
        )
    if not (np.isfinite(out["image_embeds_norm"]).all() and np.isfinite(out["text_embeds_norm"]).all()):
        raise ValueError(f"Non-finite values in cached embeddings: {npz_path}")
    return out
