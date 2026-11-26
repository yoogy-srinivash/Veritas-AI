"""End-to-end Phase A1 DGM4 dataset acquisition, deduplication, audit, and manifest freezing."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import CLIPTokenizerFast

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dedup import (
    assert_zero_leakage,
    assign_connected_content_groups,
    check_cross_split_leakage,
    compute_file_sha256,
    compute_image_phash,
    detect_conflicting_identical_inputs,
    normalize_caption_for_dedup,
)
from src.data.dgm4_acquire import (
    audit_dgm4_metadata,
    check_disk_budget,
    download_dgm4_archives,
    extract_selected_images_from_archives,
    inspect_dgm4_remote_repo,
    download_dgm4_metadata,
)
from src.data.preprocess import (
    CLIP_MAX_TOKENS,
    bbox_center_crop_retention,
    inspect_image_file,
    normalize_caption,
)
from src.data.sampling import compute_train_class_weights, select_dgm4_subset
from src.data.schema import (
    SUPPORTED_DGM4_CATEGORIES,
    UNKNOWN,
    UnifiedManifestRecord,
    build_dgm4_manifest_record,
)
from src.evaluation.sample_viz import generate_sample_visualization_html
from src.evaluation.shortcut_audit import run_metadata_shortcut_audit

MANIFEST_VERSION = "dgm4_v1"


def run_metadata_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Step 1: Pin DGM4 revision, download train/val/test JSONs, audit counts, and check disk budget."""
    configure_local_caches(cfg)
    raw_dgm4 = Path(cfg["resolved_paths"]["data_raw"]) / "dgm4"
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    remote = inspect_dgm4_remote_repo()
    revision = remote["pinned_revision"]
    meta_paths = download_dgm4_metadata(raw_dgm4, revision=revision)
    meta_audit = audit_dgm4_metadata(meta_paths)

    archive_bytes = sum(
        f["size_bytes"]
        for f in remote["files"]
        if f["rfilename"].endswith(".zip")
    )
    # 15,000 extracted JPEGs (~60 KB avg) ~ 0.9 GB + 10.53 GB compressed archives
    estimated_extracted_bytes = int(1.5 * 1e9)
    budget = check_disk_budget(
        Path(cfg["resolved_paths"]["data_raw"]),
        required_bytes=archive_bytes + estimated_extracted_bytes,
        min_free_after_gb=10.0,
    )

    out = {
        "remote_repo": remote,
        "metadata_audit": meta_audit,
        "disk_budget_estimate": budget,
    }
    with open(reports_dir / "dgm4_metadata_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def _summarize_numeric(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def run_build_stage(cfg: dict[str, Any], target_total: int = 15000) -> dict[str, Any]:
    """Step 2: Acquire archives, sample group-diverse ~15k subset, extract, audit, and freeze manifests."""
    cache_dirs = configure_local_caches(cfg)
    raw_dgm4 = Path(cfg["resolved_paths"]["data_raw"]) / "dgm4"
    img_root = Path(cfg["resolved_paths"]["data_processed"]) / "dgm4_subset"
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    meta_audit_path = reports_dir / "dgm4_metadata_audit.json"
    if not meta_audit_path.exists():
        meta_stage = run_metadata_stage(cfg)
    else:
        with open(meta_audit_path, "r", encoding="utf-8") as f:
            meta_stage = json.load(f)

    revision = meta_stage["remote_repo"]["pinned_revision"]
    if not meta_stage["disk_budget_estimate"]["within_budget"]:
        raise RuntimeError(f"Insufficient disk budget on D: {meta_stage['disk_budget_estimate']}")

    # 1. Load raw JSON splits
    raw_splits: dict[str, list[dict[str, Any]]] = {}
    for sp in ("train", "val", "test"):
        with open(raw_dgm4 / "metadata" / f"{sp}.json", "r", encoding="utf-8") as f:
            raw_splits[sp] = json.load(f)

    # 2. Group-diverse, eval-protected subset selection (~15,000)
    seed = int(cfg["project"]["seed"])
    ratios = cfg["datasets"]["dgm4"]["split_ratios"]
    selected, sampling_audit = select_dgm4_subset(
        raw_splits,
        total_target=target_total,
        split_ratios=(float(ratios["train"]), float(ratios["val"]), float(ratios["test"])),
        seed=seed,
    )

    # 3. Determine required zip archives and download resumably
    needed_archives = sorted(
        {
            f"{p.split('/')[1]}/{p.split('/')[2]}.zip"
            for sp_items in selected.values()
            for it in sp_items
            for p in [str(it["image"]).replace("\\", "/")]
            if p.startswith("DGM4/")
        }
    )
    archive_map = download_dgm4_archives(raw_dgm4, revision=revision, archive_rel_paths=needed_archives)

    # 4. Extract ONLY selected images safely
    all_selected_items = [
        (sp, it) for sp in ("train", "val", "test") for it in selected[sp]
    ]
    req_rel_paths = sorted({str(it["image"]).replace("\\", "/") for _, it in all_selected_items})
    extract_report = extract_selected_images_from_archives(archive_map, req_rel_paths, img_root)

    # 5. Validate every image, normalize captions, tokenize with CLIP, compute SHA-256 + pHash
    tokenizer = CLIPTokenizerFast.from_pretrained(
        cfg["models"]["clip"]["backbone_id"],
        cache_dir=cache_dirs["hf_cache"],
    )

    records: list[UnifiedManifestRecord] = []
    meta_rows: list[dict[str, Any]] = []
    corrupted_or_missing: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()

    for sp, item in all_selected_items:
        rel_img = str(item["image"]).replace("\\", "/")
        abs_img = img_root / rel_img
        img_stats = inspect_image_file(abs_img)
        if not img_stats.decodable:
            corrupted_or_missing.append({"split": sp, "id": item["id"], "image": rel_img, "error": img_stats.error})
            continue

        norm_cap = normalize_caption(item.get("text"))
        if not norm_cap:
            corrupted_or_missing.append({"split": sp, "id": item["id"], "image": rel_img, "error": "empty_caption"})
            continue

        rec = build_dgm4_manifest_record(
            {**item, "text": norm_cap},
            split=sp,
            dataset_version=f"rshaojimmy/DGM4@{revision[:12]}",
        )
        # Ensure unique sample_id even if raw ID collided
        if rec.sample_id in seen_sample_ids:
            rec.sample_id = f"{rec.sample_id}_{len(seen_sample_ids)}"
        seen_sample_ids.add(rec.sample_id)

        rec.image_sha256 = compute_file_sha256(abs_img)
        rec.perceptual_hash = compute_image_phash(abs_img)

        tok_ids = tokenizer(norm_cap, truncation=False, padding=False)["input_ids"]
        tok_len = len(tok_ids)
        fbox = item.get("fake_image_box") or []
        ftext = item.get("fake_text_pos") or []
        crop_ret = bbox_center_crop_retention(fbox, img_stats.width or 0, img_stats.height or 0)

        records.append(rec)
        meta_rows.append(
            {
                "sample_id": rec.sample_id,
                "split": sp,
                "image_path": rec.image_path,
                "caption": norm_cap,
                "content_group_id": rec.content_group_id,
                "manipulation_category": rec.manipulation_category,
                "generator_name": rec.generator_name,
                "overall_manipulation_label": rec.overall_manipulation_label,
                "visual_manipulation_label": rec.visual_manipulation_label,
                "textual_manipulation_label": rec.textual_manipulation_label,
                "image_origin_label": rec.image_origin_label,
                "image_text_consistency_label": rec.image_text_consistency_label,
                "width": img_stats.width,
                "height": img_stats.height,
                "aspect_ratio": img_stats.aspect_ratio,
                "image_format": img_stats.image_format,
                "original_mode": img_stats.original_mode,
                "has_alpha": img_stats.has_alpha,
                "exif_orientation": img_stats.exif_orientation,
                "file_size_bytes": img_stats.file_size_bytes,
                "has_jpeg_quantization": img_stats.has_jpeg_quantization,
                "jpeg_qtable_mean": img_stats.jpeg_qtable_mean,
                "caption_char_len": len(norm_cap),
                "caption_word_len": len(norm_cap.split()),
                "clip_token_len": tok_len,
                "is_truncated": tok_len > CLIP_MAX_TOKENS,
                "fake_image_box": fbox,
                "fake_text_pos": ftext,
                "bbox_crop_retention": crop_ret,
            }
        )

    # 6. Connected content grouping & cross-split leakage resolution (protect val & test!)
    grouping_summary = assign_connected_content_groups(records, max_phash_hamming=4)
    conflicts = detect_conflicting_identical_inputs(records)
    pre_leak = check_cross_split_leakage(records)

    # Remove any train records whose connected content_group_id / sha256 / phash / caption leaked into val or test,
    # and remove test records overlapping val if any post-hash perceptual duplicate was found.
    val_groups = {r.content_group_id for r in records if r.split == "val"}
    val_shas = {r.image_sha256 for r in records if r.split == "val"}
    val_phashes = {r.perceptual_hash for r in records if r.split == "val"}
    val_caps = {normalize_caption_for_dedup(r.caption) for r in records if r.split == "val"}

    kept_after_val: list[tuple[UnifiedManifestRecord, dict[str, Any]]] = []
    removed_test_for_val = 0
    for r, m in zip(records, meta_rows):
        ckey = normalize_caption_for_dedup(r.caption)
        if r.split == "test" and (
            r.content_group_id in val_groups
            or r.image_sha256 in val_shas
            or r.perceptual_hash in val_phashes
            or (len(ckey) >= 12 and ckey in val_caps)
        ):
            removed_test_for_val += 1
            continue
        kept_after_val.append((r, m))

    eval_groups = {r.content_group_id for r, _ in kept_after_val if r.split in ("val", "test")}
    eval_shas = {r.image_sha256 for r, _ in kept_after_val if r.split in ("val", "test")}
    eval_phashes = {r.perceptual_hash for r, _ in kept_after_val if r.split in ("val", "test")}
    eval_caps = {normalize_caption_for_dedup(r.caption) for r, _ in kept_after_val if r.split in ("val", "test")}

    final_pairs: list[tuple[UnifiedManifestRecord, dict[str, Any]]] = []
    removed_train_for_eval = 0
    for r, m in kept_after_val:
        ckey = normalize_caption_for_dedup(r.caption)
        if r.split == "train" and (
            r.content_group_id in eval_groups
            or r.image_sha256 in eval_shas
            or r.perceptual_hash in eval_phashes
            or (len(ckey) >= 12 and ckey in eval_caps)
        ):
            removed_train_for_eval += 1
            continue
        m["content_group_id"] = r.content_group_id
        final_pairs.append((r, m))

    final_records = [r for r, _ in final_pairs]
    final_meta_rows = [m for _, m in final_pairs]
    assert_zero_leakage(final_records)
    post_leak = check_cross_split_leakage(final_records)

    # 7. Freeze split manifests + checksums
    manifest_all_path = manifests_dir / f"dgm4_manifest_{MANIFEST_VERSION}.jsonl"
    with open(manifest_all_path, "w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r.to_dict()) + "\n")

    split_files: dict[str, Path] = {}
    for sp in ("train", "val", "test"):
        sp_recs = [r.to_dict() for r in final_records if r.split == sp]
        for row in sp_recs:
            row["annotation_availability"] = json.dumps(row["annotation_availability"], sort_keys=True)
        df_sp = pd.DataFrame(sp_recs)
        sp_path = manifests_dir / f"dgm4_{sp}_{MANIFEST_VERSION}.csv"
        df_sp.to_csv(sp_path, index=False)
        split_files[sp] = sp_path

    # Train-only class weights
    train_overall = [int(r.overall_manipulation_label) for r in final_records if r.split == "train"]
    train_visual = [int(r.visual_manipulation_label) for r in final_records if r.split == "train"]
    train_textual = [int(r.textual_manipulation_label) for r in final_records if r.split == "train"]
    class_weights = {
        "overall_manipulation": compute_train_class_weights(train_overall),
        "visual_manipulation": compute_train_class_weights(train_visual),
        "textual_manipulation": compute_train_class_weights(train_textual),
    }

    checksum_files = [manifest_all_path, *split_files.values()]
    manifest_meta = {
        "manifest_version": MANIFEST_VERSION,
        "dataset_source": "rshaojimmy/DGM4",
        "dataset_revision": revision,
        "seed": seed,
        "image_root_relative": "data/processed/dgm4_subset",
        "total_samples": len(final_records),
        "split_counts": {sp: sum(1 for r in final_records if r.split == sp) for sp in ("train", "val", "test")},
        "train_class_weights": class_weights,
        "file_sha256": {p.name: compute_file_sha256(p) for p in checksum_files},
    }
    with open(manifests_dir / "manifest_metadata_v1.json", "w", encoding="utf-8") as f:
        json.dump(manifest_meta, f, indent=2)

    # 8. Generate mandatory CSV & JSON reports
    _write_distribution_reports(final_records, reports_dir)

    leakage_report = {
        "grouping_summary": grouping_summary,
        "conflicting_identical_inputs": conflicts,
        "pre_cleanup_leakage": pre_leak,
        "removed_test_for_val_overlap": removed_test_for_val,
        "removed_train_for_eval_overlap": removed_train_for_eval,
        "post_cleanup_leakage": post_leak,
        "corrupted_or_missing_samples": corrupted_or_missing,
        "extract_report": extract_report,
    }
    with open(reports_dir / "leakage_report.json", "w", encoding="utf-8") as f:
        json.dump(leakage_report, f, indent=2)

    preproc_report = _build_preprocessing_report(final_meta_rows, corrupted_or_missing)
    with open(reports_dir / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(preproc_report, f, indent=2)

    trunc_report = _build_truncation_report(final_meta_rows)
    with open(reports_dir / "caption_truncation_report.json", "w", encoding="utf-8") as f:
        json.dump(trunc_report, f, indent=2)

    shortcut_report = run_metadata_shortcut_audit(final_meta_rows, reports_dir / "metadata_shortcut_report.json")
    viz_report = generate_sample_visualization_html(
        final_meta_rows,
        image_root=img_root,
        output_html=reports_dir / "sample_visualization.html",
        per_category=5,
    )

    _write_dataset_audit_md(
        reports_dir / "dataset_audit.md",
        meta_stage=meta_stage,
        manifest_meta=manifest_meta,
        leakage_report=leakage_report,
        preproc_report=preproc_report,
        trunc_report=trunc_report,
        shortcut_report=shortcut_report,
        viz_report=viz_report,
    )

    return {
        "manifest_meta": manifest_meta,
        "leakage_free": post_leak["leakage_free"],
        "corrupted_count": len(corrupted_or_missing),
        "shortcut_val_auc": shortcut_report["tasks"]["overall_manipulation"]["hist_gb_metadata"]["roc_auc"],
        "viz_rendered": viz_report["total_rendered"],
    }


def _write_distribution_reports(records: list[UnifiedManifestRecord], reports_dir: Path) -> None:
    # 1. class_distribution.csv
    class_rows = []
    for sp in ("train", "val", "test", "all"):
        sub = records if sp == "all" else [r for r in records if r.split == sp]
        for task in (
            "overall_manipulation_label",
            "visual_manipulation_label",
            "textual_manipulation_label",
            "image_origin_label",
            "image_text_consistency_label",
        ):
            cnt = Counter(getattr(r, task) for r in sub)
            for lbl_val, n in sorted(cnt.items(), key=lambda x: str(x[0])):
                class_rows.append(
                    {
                        "split": sp,
                        "task": task,
                        "label": lbl_val,
                        "count": n,
                        "proportion": round(n / len(sub), 4) if sub else 0.0,
                    }
                )
    pd.DataFrame(class_rows).to_csv(reports_dir / "class_distribution.csv", index=False)

    # 2. manipulation_distribution.csv
    manip_rows = []
    for sp in ("train", "val", "test", "all"):
        sub = records if sp == "all" else [r for r in records if r.split == sp]
        cnt = Counter(r.manipulation_category for r in sub)
        for cat in SUPPORTED_DGM4_CATEGORIES:
            n = cnt.get(cat, 0)
            manip_rows.append(
                {
                    "split": sp,
                    "manipulation_category": cat,
                    "count": n,
                    "proportion": round(n / len(sub), 4) if sub else 0.0,
                }
            )
    pd.DataFrame(manip_rows).to_csv(reports_dir / "manipulation_distribution.csv", index=False)

    # 3. split_statistics.csv
    split_rows = []
    for sp in ("train", "val", "test"):
        sub = [r for r in records if r.split == sp]
        split_rows.append(
            {
                "split": sp,
                "num_samples": len(sub),
                "unique_content_groups": len({r.content_group_id for r in sub}),
                "unique_original_image_ids": len({r.original_image_id for r in sub}),
                "pristine_count": sum(1 for r in sub if r.overall_manipulation_label == 0),
                "manipulated_count": sum(1 for r in sub if r.overall_manipulation_label == 1),
                "visual_manip_count": sum(1 for r in sub if r.visual_manipulation_label == 1),
                "textual_manip_count": sum(1 for r in sub if r.textual_manipulation_label == 1),
                "unknown_origin_count": sum(1 for r in sub if r.image_origin_label == UNKNOWN),
                "unknown_consistency_count": sum(1 for r in sub if r.image_text_consistency_label == UNKNOWN),
            }
        )
    pd.DataFrame(split_rows).to_csv(reports_dir / "split_statistics.csv", index=False)


def _build_preprocessing_report(meta_rows: list[dict[str, Any]], corrupted: list[dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = {
        "all": meta_rows,
        "pristine": [r for r in meta_rows if r["overall_manipulation_label"] == 0],
        "visual_manipulated": [r for r in meta_rows if r["visual_manipulation_label"] == 1],
        "text_only_manipulated": [r for r in meta_rows if r["visual_manipulation_label"] == 0 and r["textual_manipulation_label"] == 1],
    }

    dist_summary: dict[str, Any] = {}
    for k, rows in by_group.items():
        dist_summary[k] = {
            "count": len(rows),
            "formats": dict(Counter(r["image_format"] for r in rows)),
            "modes": dict(Counter(r["original_mode"] for r in rows)),
            "alpha_count": sum(1 for r in rows if r["has_alpha"]),
            "exif_rotated_count": sum(1 for r in rows if r["exif_orientation"] not in (None, 1)),
            "width": _summarize_numeric([r["width"] for r in rows if r["width"] is not None]),
            "height": _summarize_numeric([r["height"] for r in rows if r["height"] is not None]),
            "aspect_ratio": _summarize_numeric([r["aspect_ratio"] for r in rows if r["aspect_ratio"] is not None]),
            "file_size_bytes": _summarize_numeric([r["file_size_bytes"] for r in rows if r["file_size_bytes"] is not None]),
            "jpeg_qtable_mean": _summarize_numeric([r["jpeg_qtable_mean"] for r in rows if r["jpeg_qtable_mean"] is not None]),
        }

    vis_rows = [r for r in meta_rows if r["visual_manipulation_label"] == 1 and len(r.get("fake_image_box") or []) == 4]
    retentions = [r["bbox_crop_retention"] for r in vis_rows]
    return {
        "total_validated": len(meta_rows),
        "corrupted_or_missing_count": len(corrupted),
        "group_distributions": dist_summary,
        "clip_center_crop_bbox_audit": {
            "visual_samples_with_bbox": len(vis_rows),
            "retention_stats": _summarize_numeric(retentions),
            "pct_with_retention_lt_0_5": round(100.0 * sum(1 for x in retentions if x < 0.5) / len(retentions), 2) if retentions else 0.0,
            "pct_fully_cropped_out_zero": round(100.0 * sum(1 for x in retentions if x == 0.0) / len(retentions), 2) if retentions else 0.0,
        },
    }


def _build_truncation_report(meta_rows: list[dict[str, Any]]) -> dict[str, Any]:
    char_lens = [r["caption_char_len"] for r in meta_rows]
    word_lens = [r["caption_word_len"] for r in meta_rows]
    tok_lens = [r["clip_token_len"] for r in meta_rows]
    trunc_rows = [r for r in meta_rows if r["is_truncated"]]

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in SUPPORTED_DGM4_CATEGORIES:
        sub = [r for r in meta_rows if r["manipulation_category"] == cat]
        if not sub:
            continue
        n_tr = sum(1 for r in sub if r["is_truncated"])
        by_cat[cat] = {
            "count": len(sub),
            "truncated_count": n_tr,
            "truncated_pct": round(100.0 * n_tr / len(sub), 2),
            "max_tokens": max(r["clip_token_len"] for r in sub),
        }

    # Check if truncated textual-manipulation samples have fake_text_pos beyond token window
    trunc_txt_examples = []
    for r in trunc_rows:
        if len(trunc_txt_examples) < 10:
            trunc_txt_examples.append(
                {
                    "sample_id": r["sample_id"],
                    "category": r["manipulation_category"],
                    "clip_token_len": r["clip_token_len"],
                    "word_len": r["caption_word_len"],
                    "fake_text_pos": r["fake_text_pos"],
                    "caption_preview": r["caption"][:250],
                }
            )

    return {
        "total_captions": len(meta_rows),
        "empty_captions": sum(1 for r in meta_rows if r["caption_char_len"] == 0),
        "clip_max_tokens": CLIP_MAX_TOKENS,
        "truncated_count": len(trunc_rows),
        "truncated_pct": round(100.0 * len(trunc_rows) / len(meta_rows), 2) if meta_rows else 0.0,
        "char_length_stats": _summarize_numeric(char_lens),
        "word_length_stats": _summarize_numeric(word_lens),
        "clip_token_length_stats": _summarize_numeric(tok_lens),
        "truncation_by_category": by_cat,
        "representative_truncated_examples": trunc_txt_examples,
    }


def _write_dataset_audit_md(
    out_path: Path,
    meta_stage: dict[str, Any],
    manifest_meta: dict[str, Any],
    leakage_report: dict[str, Any],
    preproc_report: dict[str, Any],
    trunc_report: dict[str, Any],
    shortcut_report: dict[str, Any],
    viz_report: dict[str, Any],
) -> None:
    overall_sc = shortcut_report["tasks"]["overall_manipulation"]
    vis_sc = shortcut_report["tasks"]["visual_manipulation"]
    crop_audit = preproc_report["clip_center_crop_bbox_audit"]

    md = f"""# Phase A1 Dataset Audit Report (DGM4)

- **Dataset**: `{manifest_meta['dataset_source']}` (pinned commit `{manifest_meta['dataset_revision']}`)
- **Manifest Version**: `{manifest_meta['manifest_version']}`
- **Total Usable Samples**: `{manifest_meta['total_samples']}` (`train`: {manifest_meta['split_counts']['train']}, `val`: {manifest_meta['split_counts']['val']}, `test`: {manifest_meta['split_counts']['test']})
- **Full Remote Dataset Size**: {meta_stage['metadata_audit']['overall_totals']['total_samples']:,} raw entries across 10.73 GB

## 1. Leakage & Duplicate Prevention
- **Unique Content Groups**: {leakage_report['grouping_summary']['unique_content_groups']}
- **Exact SHA-256 Duplicate Clusters**: {leakage_report['grouping_summary']['exact_sha256_duplicate_clusters']}
- **Near-Duplicate pHash Candidate Pairs (<=4 bits)**: {leakage_report['grouping_summary']['near_phash_candidate_pairs']}
- **Removed Eval-Protected Records**: test-for-val={leakage_report['removed_test_for_val_overlap']}, train-for-eval={leakage_report['removed_train_for_eval_overlap']}
- **Post-Cleanup Cross-Split Leakage**: `leakage_free = {leakage_report['post_cleanup_leakage']['leakage_free']}` (violations = {leakage_report['post_cleanup_leakage']['total_cross_split_violations']})

## 2. Image Preprocessing & Crop Coverage
- **Corrupted / Missing Images**: {preproc_report['corrupted_or_missing_count']}
- **CLIP `CenterCrop(224)` BBox Retention (visual manipulations)**: mean={crop_audit['retention_stats'].get('mean')}, <50% retained={crop_audit['pct_with_retention_lt_0_5']}%, 0% retained={crop_audit['pct_fully_cropped_out_zero']}%

## 3. Text Preprocessing & CLIP Token Truncation
- **Empty Captions**: {trunc_report['empty_captions']}
- **Exceeding 77 Tokens**: {trunc_report['truncated_count']} / {trunc_report['total_captions']} ({trunc_report['truncated_pct']}%)

## 4. Metadata Shortcut Diagnostic (Validation Split)
- **Overall Manipulation**: Majority Acc={overall_sc['majority_baseline']['accuracy']} vs Metadata LogReg AUC={overall_sc['logistic_regression_metadata']['roc_auc']} vs Metadata HistGB AUC={overall_sc['hist_gb_metadata']['roc_auc']}
- **Visual Manipulation**: Majority Acc={vis_sc['majority_baseline']['accuracy']} vs Metadata LogReg AUC={vis_sc['logistic_regression_metadata']['roc_auc']} vs Metadata HistGB AUC={vis_sc['hist_gb_metadata']['roc_auc']}

## 5. Representative Visualization
- Rendered {viz_report['total_rendered']} examples across all {viz_report['categories_rendered']} categories into `reports/sample_visualization.html`.
- Automated flags count: {len(viz_report['flagged_samples'])}.
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase A1 DGM4 Dataset Preparation")
    parser.add_argument("--stage", choices=["metadata", "build", "all"], default="all")
    parser.add_argument("--target-total", type=int, default=15000)
    args = parser.parse_args()

    cfg = load_config()
    if args.stage in ("metadata", "all"):
        meta_res = run_metadata_stage(cfg)
        print("METADATA_STAGE_DONE:", json.dumps({
            "pinned_revision": meta_res["remote_repo"]["pinned_revision"],
            "raw_total": meta_res["metadata_audit"]["overall_totals"]["total_samples"],
            "disk_budget": meta_res["disk_budget_estimate"],
        }))
    if args.stage in ("build", "all"):
        build_res = run_build_stage(cfg, target_total=args.target_total)
        print("BUILD_STAGE_DONE:", json.dumps(build_res))


if __name__ == "__main__":
    main()
