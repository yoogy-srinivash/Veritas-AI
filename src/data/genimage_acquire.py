"""Selective GenImage acquisition via pinned Hugging Face Arrow IPC HTTP streaming,
with uniqueness checks, JPEG/PNG/resolution bias auditing, and unified manifest generation.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from huggingface_hub import HfApi
from PIL import Image

from src.config import configure_local_caches, load_config
from src.data.dedup import compute_file_sha256, compute_image_phash, find_near_duplicate_phash_pairs
from src.data.dgm4_acquire import check_disk_budget
from src.data.preprocess import inspect_image_file
from src.data.schema import UNKNOWN, UnifiedManifestRecord

GENIMAGE_REPO_ID = "nebula/GenImage-arrow"
GENIMAGE_REVISION = "3f4b9f921a673be09a93b335ed728cea0c6ecf33"
GENIMAGE_GENERATORS = (
    "ADM",
    "BigGAN",
    "Midjourney",
    "VQDM",
    "glide",
    "stable_diffusion_v_1_4",
    "stable_diffusion_v_1_5",
    "wukong",
)

# Standard JPEG luminance quantization table at quality=50 (ITU-T T.81 Annex K) for approximate QF estimation
_STD_LUMA_Q50 = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float64,
)


def estimate_ijg_jpeg_quality(image_path: Path) -> int | None:
    """Estimate approximate IJG JPEG quality factor [1..100] from luminance DQT table."""
    try:
        with Image.open(image_path) as im:
            qt = getattr(im, "quantization", None)
            if not qt or 0 not in qt:
                return None
            q0 = np.asarray(qt[0], dtype=np.float64)
            if q0.size != 64:
                return None
            best_q = 50
            best_err = float("inf")
            for q in range(1, 101):
                scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
                tbl = np.clip(np.floor((_STD_LUMA_Q50 * scale + 50.0) / 100.0), 1.0, 255.0)
                err = float(np.mean((tbl - q0) ** 2))
                if err < best_err:
                    best_err = err
                    best_q = q
            return int(best_q)
    except Exception:
        return None


def _stream_rows_from_shard(url: str, target_label: int, max_rows: int) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        reader = pa.ipc.open_stream(r.raw)
        for batch in reader:
            paths = batch["image_path"].to_pylist()
            blobs = batch["image"].to_pylist()
            labels = batch["label"].to_pylist()
            for p, b, lbl in zip(paths, blobs, labels):
                if int(lbl) == target_label:
                    collected.append({"orig_rel_path": str(p), "bytes": b, "label": int(lbl)})
                    if len(collected) >= max_rows:
                        return collected
    return collected


def acquire_genimage_subset(
    cfg: dict[str, Any],
    per_generator_per_class: int = 150,
) -> dict[str, Any]:
    """Stream a balanced ~2,400-image GenImage subset across all 8 generators, deduplicate, and audit."""
    configure_local_caches(cfg)
    root = Path(cfg["project_root"])
    out_root = Path(cfg["resolved_paths"]["data_processed"]) / "genimage_subset"
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    out_root.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Check disk budget (2,400 images ~ 0.6-1.2 GB)
    budget = check_disk_budget(out_root, required_bytes=int(1.5 * 1e9), min_free_after_gb=10.0)
    if not budget["within_budget"]:
        raise RuntimeError(f"Insufficient disk space on D: for GenImage subset: {budget}")

    api = HfApi()
    di = api.dataset_info(GENIMAGE_REPO_ID, files_metadata=True, revision=GENIMAGE_REVISION)
    raw_items: list[dict[str, Any]] = []

    # Oversample slightly per class (buffer +20) in case any corrupted/duplicate files are filtered
    fetch_n = per_generator_per_class + 20
    for gen in GENIMAGE_GENERATORS:
        shards = sorted(
            s.rfilename
            for s in di.siblings
            if s.rfilename.startswith(f"data/test/{gen}/") and s.rfilename.endswith(".arrow")
        )
        first_url = f"https://huggingface.co/datasets/{GENIMAGE_REPO_ID}/resolve/{GENIMAGE_REVISION}/{shards[0]}"
        last_url = f"https://huggingface.co/datasets/{GENIMAGE_REPO_ID}/resolve/{GENIMAGE_REVISION}/{shards[-1]}"

        real_rows = _stream_rows_from_shard(first_url, target_label=0, max_rows=fetch_n)
        fake_rows = _stream_rows_from_shard(last_url, target_label=1, max_rows=fetch_n)

        for cls_dir, rows in [("0_real", real_rows), ("1_fake", fake_rows)]:
            target_dir = out_root / gen / cls_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            kept_for_cls = 0
            for row in rows:
                if kept_for_cls >= per_generator_per_class:
                    break
                fname = Path(row["orig_rel_path"]).name
                dest = target_dir / fname
                if not dest.exists() or dest.stat().st_size == 0:
                    with open(dest, "wb") as f:
                        f.write(row["bytes"])
                st = inspect_image_file(dest)
                if not st.decodable:
                    dest.unlink(missing_ok=True)
                    continue
                kept_for_cls += 1
                rel_from_subset = f"{gen}/{cls_dir}/{fname}"
                raw_items.append(
                    {
                        "generator": gen,
                        "label": row["label"],
                        "orig_rel_path": row["orig_rel_path"],
                        "image_path": rel_from_subset,
                        "abs_path": dest,
                        "stats": st,
                    }
                )

    # Deduplicate by SHA-256 and 64-bit pHash (keeping deterministic first occurrence per hash)
    seen_shas: dict[str, str] = {}
    seen_orig_names: dict[str, str] = {}
    unique_items: list[dict[str, Any]] = []
    sha_dups_removed: list[dict[str, str]] = []

    for it in raw_items:
        sha = compute_file_sha256(it["abs_path"])
        ph = compute_image_phash(it["abs_path"])
        fname = Path(it["image_path"]).name
        it["sha256"] = sha
        it["phash"] = ph
        it["jpeg_qf_est"] = estimate_ijg_jpeg_quality(it["abs_path"]) if it["stats"].image_format == "JPEG" else None

        if sha in seen_shas:
            sha_dups_removed.append({"dropped": it["image_path"], "kept": seen_shas[sha], "reason": "exact_sha256"})
            continue
        if it["label"] == 0 and fname in seen_orig_names:
            sha_dups_removed.append({"dropped": it["image_path"], "kept": seen_orig_names[fname], "reason": "duplicate_real_filename"})
            continue
        seen_shas[sha] = it["image_path"]
        if it["label"] == 0:
            seen_orig_names[fname] = it["image_path"]
        unique_items.append(it)

    # Check near-duplicate pHash pairs (<= 4 bits) and drop any cross-sample near duplicates
    near_pairs = find_near_duplicate_phash_pairs([it["phash"] for it in unique_items], max_hamming=4)
    to_drop_idx: set[int] = set()
    near_dups_removed: list[dict[str, Any]] = []
    for i, j, dist in near_pairs:
        if j not in to_drop_idx:
            to_drop_idx.add(j)
            near_dups_removed.append({
                "dropped": unique_items[j]["image_path"],
                "kept": unique_items[i]["image_path"],
                "phash_hamming": dist,
            })

    final_items = [it for idx, it in enumerate(unique_items) if idx not in to_drop_idx]

    # Build UnifiedManifestRecord list + metadata CSV
    records: list[UnifiedManifestRecord] = []
    bias_rows: list[dict[str, Any]] = []
    for idx, it in enumerate(final_items):
        st = it["stats"]
        gen = it["generator"]
        lbl = int(it["label"])
        sid = f"genimage_{gen}_{lbl}_{idx:05d}"
        orig_id = Path(it["image_path"]).stem
        rec = UnifiedManifestRecord(
            sample_id=sid,
            dataset_source="GenImage",
            dataset_version=f"{GENIMAGE_REPO_ID}@{GENIMAGE_REVISION[:12]}",
            image_path=it["image_path"],
            caption=None,
            original_image_id=orig_id,
            original_caption_id=UNKNOWN,
            content_group_id=f"genimage_grp_{it['sha256'][:12]}",
            image_origin_label=lbl,
            visual_manipulation_label=UNKNOWN,
            textual_manipulation_label=UNKNOWN,
            overall_manipulation_label=UNKNOWN,
            image_text_consistency_label=UNKNOWN,
            manipulation_category="synthetic_full_image" if lbl == 1 else "real_natural",
            generator_name=f"real:{gen}" if lbl == 0 else gen,
            annotation_availability={
                "overall_manipulation": False,
                "visual_manipulation": False,
                "textual_manipulation": False,
                "image_origin": True,
                "image_text_consistency": False,
                "factual_credibility": False,
            },
            image_sha256=it["sha256"],
            perceptual_hash=it["phash"],
            split="test",
        )
        records.append(rec)
        bias_rows.append(
            {
                "sample_id": sid,
                "generator_folder": gen,
                "label": lbl,
                "image_path": it["image_path"],
                "image_format": st.image_format,
                "width": st.width,
                "height": st.height,
                "aspect_ratio": st.aspect_ratio,
                "file_size_bytes": st.file_size_bytes,
                "jpeg_qf_est": it["jpeg_qf_est"],
                "is_sub_224": bool((st.width or 0) < 224 or (st.height or 0) < 224),
            }
        )

    # Save frozen GenImage manifest CSV & metadata
    manifest_rows = [r.to_dict() for r in records]
    for row in manifest_rows:
        row["annotation_availability"] = json.dumps(row["annotation_availability"], sort_keys=True)
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_csv = manifests_dir / "genimage_eval_v1.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    bias_df = pd.DataFrame(bias_rows)
    bias_df.to_csv(reports_dir / "genimage_metadata_table.csv", index=False)

    # Class & generator distribution CSV
    dist_rows = []
    for gen in GENIMAGE_GENERATORS:
        sub = bias_df[bias_df["generator_folder"] == gen]
        dist_rows.append(
            {
                "generator": gen,
                "total": len(sub),
                "real_count": int((sub["label"] == 0).sum()),
                "synthetic_count": int((sub["label"] == 1).sum()),
                "real_formats": json.dumps(dict(Counter(sub[sub["label"] == 0]["image_format"]))),
                "fake_formats": json.dumps(dict(Counter(sub[sub["label"] == 1]["image_format"]))),
                "real_median_wh": f"{int(sub[sub['label'] == 0]['width'].median())}x{int(sub[sub['label'] == 0]['height'].median())}",
                "fake_median_wh": f"{int(sub[sub['label'] == 1]['width'].median())}x{int(sub[sub['label'] == 1]['height'].median())}",
                "sub_224_count": int(sub["is_sub_224"].sum()),
            }
        )
    pd.DataFrame(dist_rows).to_csv(reports_dir / "genimage_class_distribution.csv", index=False)

    # Bias audit JSON
    def _cls_bias_stats(sub_df: pd.DataFrame) -> dict[str, Any]:
        qfs = sub_df["jpeg_qf_est"].dropna().to_numpy()
        return {
            "count": len(sub_df),
            "formats": dict(Counter(sub_df["image_format"])),
            "width_min_med_max": [int(sub_df["width"].min()), int(sub_df["width"].median()), int(sub_df["width"].max())],
            "height_min_med_max": [int(sub_df["height"].min()), int(sub_df["height"].median()), int(sub_df["height"].max())],
            "sub_224_count": int(sub_df["is_sub_224"].sum()),
            "file_size_kb_med": round(float(sub_df["file_size_bytes"].median() / 1024.0), 1),
            "jpeg_qf_count": int(len(qfs)),
            "jpeg_qf_med": int(np.median(qfs)) if len(qfs) else None,
            "jpeg_qf_distribution_top5": dict(Counter(int(x) for x in qfs).most_common(5)),
        }

    bias_audit = {
        "repo_id": GENIMAGE_REPO_ID,
        "pinned_revision": GENIMAGE_REVISION,
        "license": "cc-by-nc-sa-4.0",
        "total_acquired_raw": len(raw_items),
        "unique_final_count": len(final_items),
        "real_count": int((bias_df["label"] == 0).sum()),
        "synthetic_count": int((bias_df["label"] == 1).sum()),
        "real_bias_profile": _cls_bias_stats(bias_df[bias_df["label"] == 0]),
        "synthetic_bias_profile": _cls_bias_stats(bias_df[bias_df["label"] == 1]),
        "per_generator_summary": dist_rows,
        "bias_observation": (
            "Severe format/compression asymmetry exists in raw GenImage: natural ImageNet photos are overwhelmingly JPEG, "
            "whereas AI-generated outputs across generators are predominantly lossless PNGs with generator-specific native resolutions "
            "(e.g., 256x256 for ADM/VQDM/glide/BigGAN, 512x512 for SD1.4/SD1.5/wukong, 1024x1024 for Midjourney)."
        ),
    }
    with open(reports_dir / "genimage_bias_audit.json", "w", encoding="utf-8") as f:
        json.dump(bias_audit, f, indent=2)

    dup_report = {
        "raw_streamed": len(raw_items),
        "exact_sha256_or_filename_duplicates_removed": len(sha_dups_removed),
        "near_phash_duplicates_removed": len(near_dups_removed),
        "unique_final_count": len(final_items),
        "sample_removed": sha_dups_removed[:10] + near_dups_removed[:10],
    }
    with open(reports_dir / "genimage_duplicate_report.json", "w", encoding="utf-8") as f:
        json.dump(dup_report, f, indent=2)

    meta_out = {
        "manifest_version": "genimage_eval_v1",
        "source_repo": GENIMAGE_REPO_ID,
        "pinned_revision": GENIMAGE_REVISION,
        "image_root_relative": "data/processed/genimage_subset",
        "total_samples": len(final_items),
        "manifest_sha256": compute_file_sha256(manifest_csv),
        "disk_budget_before_acquire": budget,
    }
    with open(manifests_dir / "genimage_manifest_metadata_v1.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    return meta_out


if __name__ == "__main__":
    print("GENIMAGE_ACQUIRE_DONE:", json.dumps(acquire_genimage_subset(load_config())))
