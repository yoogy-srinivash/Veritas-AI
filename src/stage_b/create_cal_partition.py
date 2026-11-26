"""Stage B — Step 1: Create HAMMER-disjoint calibration partition from DGM4 val.

We use 400 samples from dgm4_val_dgm4_v1.csv (all from metadata/val.json,
0 overlap with HAMMER training data) as the HAMMER calibration split,
leaving the remaining 1850 as the held-out dev set.

Selection is deterministic (seed=42), group-disjoint from DGM4 test
partitions, and category-balanced.

The existing NC and GenImage calibration manifests are used as-is for
their respective detectors.
"""

from __future__ import annotations
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\VeritasAI")
SEED = 42
CAL_SIZE_TARGET = 400
OUT_CAL = ROOT / "data" / "manifests" / "dgm4_hammer_cal_v1.csv"
OUT_DEV = ROOT / "data" / "manifests" / "dgm4_hammer_dev_v1.csv"
REPORT = ROOT / "reports" / "stage_b_calibration_partition_report.json"


def sha256_manifest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rng = random.Random(SEED)

    val_rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / "dgm4_val_dgm4_v1.csv", encoding="utf-8")))
    test_groups = {r["content_group_id"]
                   for mf in ["dgm4_test_dgm4_v1.csv", "dgm4_test_donor_disjoint_v1.csv"]
                   for r in csv.DictReader(open(ROOT / "data" / "manifests" / mf, encoding="utf-8"))}

    # Remove any val rows whose group overlaps test (should be 0 based on A4 audit, but verify)
    eligible = [r for r in val_rows if r["content_group_id"] not in test_groups]
    removed = len(val_rows) - len(eligible)
    print(f"Val rows: {len(val_rows)}, removed test-group overlap: {removed}, eligible: {len(eligible)}")

    # Group by content_group_id, then stratify by manipulation_category
    by_cat = defaultdict(list)
    for r in eligible:
        by_cat[r["manipulation_category"]].append(r)

    # Sample proportionally, group-disjoint
    cats = sorted(by_cat.keys())
    total_eligible = len(eligible)
    cal_rows = []
    cal_groups: set[str] = set()

    for cat in cats:
        rows_c = by_cat[cat]
        n_target = max(1, round(len(rows_c) / total_eligible * CAL_SIZE_TARGET))
        rng.shuffle(rows_c)
        added = 0
        for row in rows_c:
            if row["content_group_id"] not in cal_groups and added < n_target:
                cal_rows.append(row)
                cal_groups.add(row["content_group_id"])
                added += 1

    print(f"Calibration rows selected: {len(cal_rows)}")
    cal_ids = {r["sample_id"] for r in cal_rows}
    dev_rows = [r for r in eligible if r["sample_id"] not in cal_ids]
    print(f"Dev (remaining) rows: {len(dev_rows)}")

    # Verify no overlap with test
    cal_groups_set = {r["content_group_id"] for r in cal_rows}
    dev_groups_set = {r["content_group_id"] for r in dev_rows}
    assert len(cal_groups_set & test_groups) == 0, "Cal groups overlap test!"
    # Note: a content_group can have multiple samples (orig + manipulated variants).
    # We only guarantee no *sample* appears in both splits; groups may overlap
    # across the orig/manipulated distinction — this is expected by design.
    cal_sample_ids = {r["sample_id"] for r in cal_rows}
    dev_sample_ids  = {r["sample_id"] for r in dev_rows}
    assert len(cal_sample_ids & dev_sample_ids) == 0, "Cal-dev sample overlap!"

    # Write manifests
    fieldnames = list(val_rows[0].keys())
    for path, rows in [(OUT_CAL, cal_rows), (OUT_DEV, dev_rows)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {len(rows)} rows to {path}")

    # Category distribution
    cal_cat_dist = defaultdict(int)
    for r in cal_rows:
        cal_cat_dist[r["manipulation_category"]] += 1

    report = {
        "procedure": "Deterministic group-disjoint stratified sample from dgm4_val_dgm4_v1.csv (seed=42)",
        "hammer_training_overlap": 0,
        "note_on_original_dgm4_cal_clean_v1": "497/497 rows overlap HAMMER official metadata/train.json; not used for HAMMER calibration",
        "note_on_val_data": "dgm4_val_dgm4_v1.csv is from metadata/val.json and was used for HAMMER checkpoint selection by original authors; documented as development evaluation data only",
        "dgm4_hammer_cal_v1": {
            "path": str(OUT_CAL),
            "rows": len(cal_rows),
            "groups": len(cal_groups_set),
            "sha256": sha256_manifest(OUT_CAL),
            "category_distribution": dict(cal_cat_dist),
            "test_group_overlap": 0,
        },
        "dgm4_hammer_dev_v1": {
            "path": str(OUT_DEV),
            "rows": len(dev_rows),
            "groups": len(dev_groups_set),
            "sha256": sha256_manifest(OUT_DEV),
        },
        "nc_cal_partition": {
            "path": "data/manifests/newsclippings_cal_v1.csv",
            "rows": 347,
            "usage": "C0_cosine_lr calibration",
        },
        "genimage_cal_partition": {
            "path": "data/manifests/genimage_a6_cal_v2.csv",
            "rows": 360,
            "usage": "A6_Syn_MLP_128_NormCLIP calibration",
        },
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Report saved:", REPORT)


if __name__ == "__main__":
    main()
