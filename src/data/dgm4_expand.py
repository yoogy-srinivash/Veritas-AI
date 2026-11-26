"""Phase A6.1: Expand eligible DGM4 training pool to ~30,000 samples with strict
leakage exclusion (DGM4 val/cal/test, NewsCLIPpings all splits, VERITE captions),
nested 9,779 -> 20,000 -> 30,000 subsets, and bbox/text_pos sidecar annotations.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import (
    compute_file_sha256,
    compute_image_phash,
    find_near_duplicate_phash_pairs,
    normalize_caption_for_dedup,
)
from src.data.dgm4_acquire import check_disk_budget, extract_selected_images_from_archives
from src.data.eligibility import assign_oof_groups, extract_donor_id
from src.data.preprocess import bbox_center_crop_retention, inspect_image_file, normalize_caption
from src.data.schema import DGM4_CATEGORY_BITS, SUPPORTED_DGM4_CATEGORIES, UNKNOWN, build_dgm4_manifest_record


def _load_verite_captions(raw_dir: Path) -> set[str]:
    zpath = raw_dir / "verite_meta" / "VERITE.zip"
    caps: set[str] = set()
    if not zpath.exists():
        return caps
    with zipfile.ZipFile(zpath) as zf:
        for csv_name in ("VERITE/VERITE.csv", "VERITE/VERITE_articles.csv"):
            if csv_name not in zf.namelist():
                continue
            reader = csv.DictReader(io.StringIO(zf.read(csv_name).decode("utf-8", errors="replace")))
            for row in reader:
                for col in ("caption", "true_caption", "false_caption"):
                    v = row.get(col)
                    if v:
                        ck = normalize_caption_for_dedup(v)
                        if len(ck) >= 12:
                            caps.add(ck)
    return caps


def _build_archive_map(raw_dgm4_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for sub in ("origin", "manipulation"):
        for zp in sorted((raw_dgm4_dir / sub).glob("*.zip")):
            out[f"{sub}/{zp.name}"] = zp
    return out


def expand_dgm4_training_pool(
    cfg: dict[str, Any] | None = None,
    target_total: int = 30000,
    seed: int = 42,
) -> dict[str, Any]:
    """Expand eligible DGM4 training manifest from 9,779 to ~30,000 samples cleanly."""
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    root = get_project_root()
    raw_dir = Path(cfg["resolved_paths"]["data_raw"])
    raw_dgm4 = raw_dir / "dgm4"
    dgm4_proc = Path(cfg["resolved_paths"]["data_processed"]) / "dgm4_subset"
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Check disk budget (20,221 images ~ 1.1 GB; require 2.5 GB headroom keeping >=10 GB free)
    budget = check_disk_budget(dgm4_proc, required_bytes=int(2.5e9), min_free_after_gb=10.0)
    if not budget["within_budget"]:
        raise RuntimeError(f"Insufficient disk space on D: for DGM4 30k expansion: {budget}")

    # 1. Load existing 9,779 eligible train & all protected manifests
    elig_v1 = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_v1.csv").reset_index(drop=True)
    protected_files = [
        "dgm4_val_dgm4_v1.csv",
        "dgm4_test_dgm4_v1.csv",
        "dgm4_test_donor_disjoint_v1.csv",
        "dgm4_cal_clean_v1.csv",
        "pilot_cal_reserved_v1.csv",
        "newsclippings_train_v1.csv",
        "newsclippings_val_v1.csv",
        "newsclippings_cal_v1.csv",
        "newsclippings_test_v1.csv",
    ]
    protected_ids: set[str] = set()
    protected_shas: set[str] = set()
    protected_phashes: set[str] = set()
    protected_caps: set[str] = _load_verite_captions(raw_dir)

    for pf in protected_files:
        p = manifests_dir / pf
        if not p.exists():
            continue
        df = load_frozen_manifest(p)
        protected_ids |= set(df["original_image_id"].astype(str))
        if "original_caption_id" in df.columns:
            protected_ids |= set(df["original_caption_id"].astype(str))
        for ip in df["image_path"].astype(str):
            d = extract_donor_id(ip)
            if d is not None:
                protected_ids.add(d)
        if "image_sha256" in df.columns:
            protected_shas |= {s for s in df["image_sha256"].astype(str) if s != UNKNOWN}
        if "perceptual_hash" in df.columns:
            protected_phashes |= {h for h in df["perceptual_hash"].astype(str) if h != UNKNOWN and len(h) == 16}
        if "caption" in df.columns:
            for c in df["caption"].fillna("").tolist():
                ck = normalize_caption_for_dedup(c)
                if len(ck) >= 12:
                    protected_caps.add(ck)

    protected_ids.discard(UNKNOWN)

    # Track existing v1 IDs/hashes/paths so we keep ALL 9,779 nested cleanly without duplicates
    existing_sids = set(elig_v1["sample_id"].astype(str))
    existing_img_paths = set(elig_v1["image_path"].astype(str))
    existing_shas = {s for s in elig_v1["image_sha256"].astype(str) if s != UNKNOWN}
    existing_oids = set(elig_v1["original_image_id"].astype(str))

    # Sanity check: ensure existing v1 has zero collision with protected sets
    v1_all_ids = set(elig_v1["original_image_id"].astype(str))
    for ip in elig_v1["image_path"].astype(str):
        d = extract_donor_id(ip)
        if d is not None:
            v1_all_ids.add(d)
    v1_caps = {normalize_caption_for_dedup(c) for c in elig_v1["caption"].fillna("")}
    assert v1_all_ids.isdisjoint(protected_ids), "Existing v1 intersects protected IDs!"
    assert v1_caps.isdisjoint(protected_caps), "Existing v1 intersects protected captions!"

    # 2. Load raw DGM4 train.json and val.json (to attach bbox/text_pos sidecar annotations safely)
    raw_train = json.loads((raw_dgm4 / "metadata" / "train.json").read_text(encoding="utf-8"))
    raw_val = json.loads((raw_dgm4 / "metadata" / "val.json").read_text(encoding="utf-8"))

    # Lookup for val & existing v1 bbox / fake_text_pos annotations
    raw_by_img_key: dict[str, dict[str, Any]] = {}
    for item in raw_train + raw_val:
        raw_by_img_key[str(item["image"]).replace("\\", "/")] = item

    # Filter candidate records from raw_train
    candidates_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected_protected_id = 0
    rejected_protected_cap = 0
    rejected_existing_v1 = 0
    rejected_duplicate_oid_pool = 0
    seen_new_oids: set[str] = set()

    for item in raw_train:
        fcls = str(item.get("fake_cls", ""))
        if fcls not in SUPPORTED_DGM4_CATEGORIES:
            continue
        oid = str(item["id"])
        img_rel = str(item["image"]).replace("\\", "/")
        donor = extract_donor_id(img_rel)
        if oid in protected_ids or (donor is not None and donor in protected_ids):
            rejected_protected_id += 1
            continue
        norm_c = normalize_caption_for_dedup(item.get("text", ""))
        if len(norm_c) < 12 or norm_c in protected_caps:
            rejected_protected_cap += 1
            continue
        sid = f"dgm4_train_{oid}_{fcls}"
        if sid in existing_sids or img_rel in existing_img_paths or oid in existing_oids:
            rejected_existing_v1 += 1
            continue
        # Prioritize unique original VisualNews IDs so each newly added record is group-independent
        if oid in seen_new_oids:
            rejected_duplicate_oid_pool += 1
            continue
        seen_new_oids.add(oid)
        candidates_by_cat[fcls].append(item)

    # Report total unique-oid eligible capacity before subsampling
    total_eligible_unique_oid_capacity = len(elig_v1) + sum(len(v) for v in candidates_by_cat.values())

    # 3. Sample ~20,221 new records balanced (~50% orig, ~50% evenly across 8 manipulated categories)
    rng = np.random.default_rng(seed)
    n_needed = max(0, target_total - len(elig_v1))
    existing_orig_count = int((elig_v1["overall_manipulation_label"].astype(int) == 0).sum())
    existing_manip_count = int((elig_v1["overall_manipulation_label"].astype(int) == 1).sum())
    target_orig_total = target_total // 2
    target_manip_total = target_total - target_orig_total
    need_orig = max(0, target_orig_total - existing_orig_count) + 120  # small buffer for rare decode/hash drops
    need_manip = max(0, target_manip_total - existing_manip_count) + 120

    manip_cats = [c for c in SUPPORTED_DGM4_CATEGORIES if c != "orig"]
    per_manip_quota = int(np.ceil(need_manip / len(manip_cats)))

    selected_items: list[dict[str, Any]] = []
    # Shuffle deterministically per category
    orig_pool = list(candidates_by_cat["orig"])
    rng.shuffle(orig_pool)
    selected_items.extend(orig_pool[:need_orig])

    for mc in manip_cats:
        pool = list(candidates_by_cat[mc])
        rng.shuffle(pool)
        selected_items.extend(pool[:per_manip_quota])

    # 4. Extract selected images from local zip archives
    archive_map = _build_archive_map(raw_dgm4)
    extract_stats = extract_selected_images_from_archives(
        archive_map=archive_map,
        required_rel_paths=[str(it["image"]) for it in selected_items],
        output_root=dgm4_proc,
    )

    # 5. Validate image decoding, SHA-256, pHash, and remove any hash collisions with protected/existing sets
    new_records = []
    new_meta_rows = []
    dropped_decode = 0
    dropped_hash_collision = 0
    seen_batch_shas: set[str] = set()

    for it in selected_items:
        img_rel = str(it["image"]).replace("\\", "/")
        abs_img = dgm4_proc / img_rel
        st = inspect_image_file(abs_img)
        if not st.decodable:
            dropped_decode += 1
            continue
        sha = compute_file_sha256(abs_img)
        ph = compute_image_phash(abs_img)
        if sha in protected_shas or sha in existing_shas or sha in seen_batch_shas or ph in protected_phashes:
            dropped_hash_collision += 1
            continue
        seen_batch_shas.add(sha)

        rec = build_dgm4_manifest_record(it, split="train")
        rec.caption = normalize_caption(rec.caption)
        rec.image_sha256 = sha
        rec.perceptual_hash = ph
        d = rec.to_dict()
        d["annotation_availability"] = json.dumps(d["annotation_availability"], sort_keys=True)
        d["donor_id"] = extract_donor_id(rec.image_path)
        new_records.append(d)

        fbox = it.get("fake_image_box") or []
        crop_ret = bbox_center_crop_retention(fbox, st.width or 0, st.height or 0) if len(fbox) == 4 else 1.0
        new_meta_rows.append(
            {
                "sample_id": rec.sample_id,
                "width": st.width,
                "height": st.height,
                "aspect_ratio": st.aspect_ratio,
                "file_size_bytes": st.file_size_bytes,
                "jpeg_qtable_mean": st.jpeg_qtable_mean,
                "fake_image_box": fbox,
                "fake_text_pos": it.get("fake_text_pos") or [],
                "bbox_center_crop_retention": crop_ret,
                "is_v1_core": False,
            }
        )

    df_new = pd.DataFrame(new_records)
    # Trim exact balanced quota up to n_needed if buffer exceeded
    df_new_0 = df_new[df_new["overall_manipulation_label"].astype(int) == 0].head(max(0, target_orig_total - existing_orig_count))
    df_new_1 = df_new[df_new["overall_manipulation_label"].astype(int) == 1]
    # Keep proportional balance across the 8 manip cats when trimming
    need_1 = max(0, target_manip_total - existing_manip_count)
    if len(df_new_1) > need_1:
        df_new_1 = (
            df_new_1.groupby("manipulation_category", group_keys=False)
            .apply(lambda g: g.head(int(np.ceil(need_1 / len(manip_cats)))))
            .head(need_1)
        )
    df_new_trimmed = pd.concat([df_new_0, df_new_1], ignore_index=True)

    # Align existing v1 columns cleanly (preserve exact v1 row order at top!)
    elig_v1_clean = elig_v1.copy()
    if "donor_id" not in elig_v1_clean.columns:
        elig_v1_clean["donor_id"] = [extract_donor_id(p) for p in elig_v1_clean["image_path"]]
    common_cols = [c for c in elig_v1_clean.columns if c != "oof_group_id"]
    df_30k = pd.concat(
        [elig_v1_clean[common_cols], df_new_trimmed[[c for c in common_cols if c in df_new_trimmed.columns]]],
        ignore_index=True,
    )
    df_30k["is_v1_core"] = [True] * len(elig_v1_clean) + [False] * len(df_new_trimmed)

    # Check near-duplicate pHashes against protected sets (band-indexed)
    # Build near-duplicate check against DGM4 val+cal+test+NC pHashes
    all_check_ph = list(protected_phashes) + df_30k["perceptual_hash"].astype(str).tolist()
    n_prot = len(protected_phashes)
    near_matches = find_near_duplicate_phash_pairs(all_check_ph, max_hamming=4)
    cross_near_drop_rows = set()
    for i, j, _ in near_matches:
        if i < n_prot and j >= n_prot:
            idx_30k = j - n_prot
            if not bool(df_30k.iloc[idx_30k]["is_v1_core"]):
                cross_near_drop_rows.add(idx_30k)
    if cross_near_drop_rows:
        keep_mask = [idx not in cross_near_drop_rows for idx in range(len(df_30k))]
        df_30k = df_30k[keep_mask].reset_index(drop=True)

    # Assign unified connected OOF groups across the expanded 30k pool
    df_30k["oof_group_id"] = assign_oof_groups(df_30k)

    # Build nested 20k slice: all 9,779 v1 + balanced half of new samples
    n_v1 = len(elig_v1_clean)
    df_only_new = df_30k.iloc[n_v1:]
    take_20k_new = max(0, 20000 - n_v1)
    n0_20k = min(take_20k_new // 2, int((df_only_new["overall_manipulation_label"].astype(int) == 0).sum()))
    n1_20k = take_20k_new - n0_20k
    s0_20k = df_only_new[df_only_new["overall_manipulation_label"].astype(int) == 0].head(n0_20k)
    s1_20k = df_only_new[df_only_new["overall_manipulation_label"].astype(int) == 1].head(n1_20k)
    df_20k = pd.concat([df_30k.iloc[:n_v1], s0_20k, s1_20k], ignore_index=True)

    # Recompute oof_group_id for 20k consistently? Keep shared oof_group_id from df_30k (same connected components)
    m20_path = manifests_dir / "dgm4_eligible_train_20k_v2.csv"
    m30_path = manifests_dir / "dgm4_eligible_train_30k_v2.csv"
    df_20k.to_csv(m20_path, index=False, encoding="utf-8")
    df_30k.to_csv(m30_path, index=False, encoding="utf-8")

    # Build aligned sidecar bbox / fake_text_pos / quality map for all 30k + val + cal (train use only for bbox/text_pos)
    v1_meta_by_sid = {r["sample_id"]: r for r in new_meta_rows}
    annotations_sidecar: dict[str, Any] = {}
    for row in df_30k.itertuples(index=False):
        sid = str(row.sample_id)
        ip = str(row.image_path).replace("\\", "/")
        raw_it = raw_by_img_key.get(ip, {})
        fbox = raw_it.get("fake_image_box") or []
        ftext = raw_it.get("fake_text_pos") or []
        if sid in v1_meta_by_sid:
            st_w = v1_meta_by_sid[sid]["width"]
            st_h = v1_meta_by_sid[sid]["height"]
            crop_ret = v1_meta_by_sid[sid]["bbox_center_crop_retention"]
        else:
            st = inspect_image_file(dgm4_proc / ip)
            st_w, st_h = st.width, st.height
            crop_ret = bbox_center_crop_retention(fbox, st_w or 0, st_h or 0) if len(fbox) == 4 else 1.0
        annotations_sidecar[sid] = {
            "width": st_w,
            "height": st_h,
            "fake_image_box": fbox,
            "fake_text_pos": ftext,
            "bbox_center_crop_retention": crop_ret,
        }

    # Also attach validation bbox/text_pos ONLY for diagnostic subgroup reporting (NOT model inference inputs!)
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    val_sidecar: dict[str, Any] = {}
    for row in val_df.itertuples(index=False):
        sid = str(row.sample_id)
        ip = str(row.image_path).replace("\\", "/")
        raw_it = raw_by_img_key.get(ip, {})
        fbox = raw_it.get("fake_image_box") or []
        ftext = raw_it.get("fake_text_pos") or []
        st = inspect_image_file(dgm4_proc / ip)
        crop_ret = bbox_center_crop_retention(fbox, st.width or 0, st.height or 0) if len(fbox) == 4 else 1.0
        val_sidecar[sid] = {
            "width": st.width,
            "height": st.height,
            "fake_image_box": fbox,
            "fake_text_pos": ftext,
            "bbox_center_crop_retention": crop_ret,
        }

    with open(manifests_dir / "dgm4_30k_annotations_v2.json", "w", encoding="utf-8") as f:
        json.dump({"train_30k": annotations_sidecar, "val_diagnostic": val_sidecar}, f)

    # Final leakage verification across df_30k vs ALL protected sets
    exp_ids = set(df_30k["original_image_id"].astype(str))
    for ip in df_30k["image_path"].astype(str):
        d = extract_donor_id(ip)
        if d is not None:
            exp_ids.add(d)
    exp_shas = set(df_30k["image_sha256"].astype(str))
    exp_phashes = set(df_30k["perceptual_hash"].astype(str))
    exp_caps = {normalize_caption_for_dedup(c) for c in df_30k["caption"].fillna("")}

    leak_audit = {
        "protected_sources": protected_files + ["VERITE.zip (captions)"],
        "rejected_from_raw_train": {
            "protected_id_or_donor": rejected_protected_id,
            "protected_or_short_caption": rejected_protected_cap,
            "already_in_v1": rejected_existing_v1,
            "duplicate_oid_in_new_pool": rejected_duplicate_oid_pool,
            "decode_failures": dropped_decode,
            "exact_hash_collisions": dropped_hash_collision,
            "near_phash_collisions": len(cross_near_drop_rows),
        },
        "total_eligible_unique_oid_capacity_in_local_dgm4": total_eligible_unique_oid_capacity,
        "final_overlaps_against_protected": {
            "id_or_donor_overlap": len(exp_ids & protected_ids),
            "sha256_overlap": len(exp_shas & protected_shas),
            "phash_overlap": len(exp_phashes & protected_phashes),
            "norm_caption_overlap": len(exp_caps & protected_caps),
        },
        "leakage_free": (
            len(exp_ids & protected_ids) == 0
            and len(exp_shas & protected_shas) == 0
            and len(exp_phashes & protected_phashes) == 0
            and len(exp_caps & protected_caps) == 0
        ),
        "verite_check_limitation": "VERITE check uses normalized captions/article texts only because external VERITE images are not unpacked locally.",
    }
    assert leak_audit["leakage_free"], f"Leakage found in 30k expansion: {leak_audit}"

    # Quality & balance audit
    off_center_removed = sum(1 for v in annotations_sidecar.values() if len(v["fake_image_box"]) == 4 and v["bbox_center_crop_retention"] == 0.0)
    partial_crop = sum(1 for v in annotations_sidecar.values() if len(v["fake_image_box"]) == 4 and 0.0 < v["bbox_center_crop_retention"] < 0.5)
    cap_words = [len(str(c).split()) for c in df_30k["caption"].fillna("")]

    disk_after = check_disk_budget(dgm4_proc, required_bytes=0, min_free_after_gb=10.0)
    qual_audit = {
        "n_v1_core": n_v1,
        "n_20k_nested": len(df_20k),
        "n_30k_expanded": len(df_30k),
        "unique_oof_groups_30k": int(df_30k["oof_group_id"].nunique()),
        "unique_original_ids_30k": int(df_30k["original_image_id"].nunique()),
        "binary_distribution_30k": {
            "0_orig": int((df_30k["overall_manipulation_label"].astype(int) == 0).sum()),
            "1_manipulated": int((df_30k["overall_manipulation_label"].astype(int) == 1).sum()),
        },
        "visual_distribution_30k": {
            "0_orig_vis": int((df_30k["visual_manipulation_label"].astype(int) == 0).sum()),
            "1_manip_vis": int((df_30k["visual_manipulation_label"].astype(int) == 1).sum()),
        },
        "textual_distribution_30k": {
            "0_orig_txt": int((df_30k["textual_manipulation_label"].astype(int) == 0).sum()),
            "1_manip_txt": int((df_30k["textual_manipulation_label"].astype(int) == 1).sum()),
        },
        "category_counts_30k": {str(k): int(v) for k, v in df_30k["manipulation_category"].value_counts().items()},
        "caption_word_count_med_max": [int(np.median(cap_words)), int(max(cap_words))],
        "bbox_crop_retention_audit": {
            "visual_manip_with_zero_center_crop_retention": off_center_removed,
            "visual_manip_with_partial_lt_50pct_retention": partial_crop,
        },
        "extract_stats": extract_stats,
        "manifest_sha256": {
            "dgm4_eligible_train_20k_v2.csv": compute_file_sha256(m20_path),
            "dgm4_eligible_train_30k_v2.csv": compute_file_sha256(m30_path),
        },
        "disk_free_after_gb": disk_after["current_free_gb"],
    }

    with open(reports_dir / "dgm4_expansion_leakage_audit_v2.json", "w", encoding="utf-8") as f:
        json.dump(leak_audit, f, indent=2)
    with open(reports_dir / "dgm4_expansion_quality_audit_v2.json", "w", encoding="utf-8") as f:
        json.dump(qual_audit, f, indent=2)

    return {
        "n_20k": len(df_20k),
        "n_30k": len(df_30k),
        "unique_oof_groups": qual_audit["unique_oof_groups_30k"],
        "binary_30k": qual_audit["binary_distribution_30k"],
        "total_unique_oid_capacity": total_eligible_unique_oid_capacity,
        "leakage_free": leak_audit["leakage_free"],
        "disk_free_after_gb": disk_after["current_free_gb"],
    }


if __name__ == "__main__":
    print("DGM4_EXPAND_DONE:", json.dumps(expand_dgm4_training_pool(load_config())))
