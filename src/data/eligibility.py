"""Eligible training pool construction, calibration isolation, and donor-safe protocol audit."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config
from src.data.dataset import load_frozen_manifest, verify_manifest_checksums
from src.data.dedup import compute_file_sha256

_DONOR_RE = re.compile(r"/(\d+)-(\d+)-(?:simswap|infoswap)\.jpg$")


def extract_donor_id(image_path: str) -> str | None:
    """Extract normalized donor VisualNews ID from face-swap filenames where present."""
    m = _DONOR_RE.search(str(image_path).replace("\\", "/"))
    if not m:
        return None
    return m.group(2).lstrip("0") or "0"


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def assign_oof_groups(df: pd.DataFrame) -> list[str]:
    """Build connected fold groups uniting content_group_id, original_image_id, and donor_id."""
    n = len(df)
    uf = _UnionFind(n)
    buckets: dict[str, list[int]] = defaultdict(list)

    for idx, row in df.iterrows():
        i = int(idx)
        buckets[f"cg:{row['content_group_id']}"].append(i)
        buckets[f"oid:{row['original_image_id']}"].append(i)
        d = extract_donor_id(str(row["image_path"]))
        if d is not None:
            buckets[f"did:{d}"].append(i)
            buckets[f"oid:{d}"].append(i)
            buckets[f"did:{row['original_image_id']}"].append(i)

    for idxs in buckets.values():
        if len(idxs) > 1:
            first = idxs[0]
            for other in idxs[1:]:
                uf.union(first, other)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[uf.find(i)].append(i)

    out = [""] * n
    for comp_idxs in comp_map.values():
        anchor = min(str(df.iloc[i]["sample_id"]) for i in comp_idxs)
        gid = f"oof_{anchor}"
        for i in comp_idxs:
            out[i] = gid
    return out


def build_eligible_train_and_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Create dgm4_eligible_train_v1.csv excluding eval-donor overlaps and calibration groups."""
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    meta_path = manifests_dir / "manifest_metadata_v1.json"
    checksums = verify_manifest_checksums(meta_path)
    if not all(checksums.values()):
        raise RuntimeError(f"Frozen dgm4_v1 checksum mismatch: {checksums}")

    train_df = load_frozen_manifest(manifests_dir / "dgm4_train_dgm4_v1.csv").reset_index(drop=True)
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv").reset_index(drop=True)
    test_df = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv").reset_index(drop=True)
    pilot_df = load_frozen_manifest(manifests_dir / "pilot_train_v1.csv").reset_index(drop=True)
    cal_df = load_frozen_manifest(manifests_dir / "pilot_cal_reserved_v1.csv").reset_index(drop=True)

    for df in (train_df, val_df, test_df, pilot_df, cal_df):
        df["donor_id"] = [extract_donor_id(p) for p in df["image_path"]]

    eval_ids = (
        set(val_df["original_image_id"])
        | set(test_df["original_image_id"])
        | set(val_df["donor_id"].dropna())
        | set(test_df["donor_id"].dropna())
    )
    cal_groups = set(cal_df["content_group_id"])
    cal_ids = set(cal_df["original_image_id"]) | set(cal_df["donor_id"].dropna())

    mask_donor_eval = train_df["original_image_id"].isin(eval_ids) | train_df["donor_id"].isin(eval_ids)
    mask_cal_group = train_df["content_group_id"].isin(cal_groups)
    mask_cal_id = train_df["original_image_id"].isin(cal_ids) | train_df["donor_id"].isin(cal_ids)
    mask_exclude = mask_donor_eval | mask_cal_group | mask_cal_id

    eligible_df = train_df[~mask_exclude].copy().reset_index(drop=True)
    eligible_df["oof_group_id"] = assign_oof_groups(eligible_df)
    eligible_df = eligible_df.drop(columns=["donor_id"])

    # Strict isolation assertions
    elig_groups = set(eligible_df["content_group_id"])
    elig_ids = set(eligible_df["original_image_id"]) | {
        d for d in (extract_donor_id(p) for p in eligible_df["image_path"]) if d is not None
    }
    assert len(set(eligible_df["sample_id"]) & set(cal_df["sample_id"])) == 0
    assert len(elig_groups & cal_groups) == 0
    assert len(elig_ids & cal_ids) == 0
    assert len(elig_ids & eval_ids) == 0
    assert len(set(pilot_df["content_group_id"]) & cal_groups) == 0

    # Check how many pilot rows remain in eligible_df (pilot had 3 rows with donor_id in cal_df)
    pilot_in_elig = set(pilot_df["sample_id"]) & set(eligible_df["sample_id"])
    pilot_excluded_for_cal_donor = sorted(set(pilot_df["sample_id"]) - set(eligible_df["sample_id"]))

    # Save versioned eligible training manifest
    elig_csv = manifests_dir / "dgm4_eligible_train_v1.csv"
    eligible_df.to_csv(elig_csv, index=False)

    # Audit the 17 shared val<->test donor IDs (metadata-only; no test predictions touched)
    val_donors = set(val_df["donor_id"].dropna())
    test_donors = set(test_df["donor_id"].dropna())
    shared_vt_donors = sorted(val_donors & test_donors)
    val_shared_rows = val_df[val_df["donor_id"].isin(shared_vt_donors)]
    test_shared_rows = test_df[test_df["donor_id"].isin(shared_vt_donors)]

    val_disjoint_df = val_df[~val_df["donor_id"].isin(shared_vt_donors)]
    test_disjoint_df = test_df[~test_df["donor_id"].isin(shared_vt_donors)]

    elig_meta = {
        "manifest_version": "dgm4_eligible_v1",
        "parent_manifest_version": "dgm4_v1",
        "original_train_count": len(train_df),
        "excluded_donor_or_target_eval_overlap": int(mask_donor_eval.sum()),
        "excluded_calibration_content_groups": int(mask_cal_group.sum()),
        "excluded_calibration_target_or_donor_ids": int(mask_cal_id.sum()),
        "total_excluded_union": int(mask_exclude.sum()),
        "eligible_train_count": len(eligible_df),
        "unique_oof_groups": int(eligible_df["oof_group_id"].nunique()),
        "eligible_overall_counts": dict(Counter(eligible_df["overall_manipulation_label"].astype(int).tolist())),
        "eligible_category_counts": dict(Counter(eligible_df["manipulation_category"].tolist())),
        "pilot_samples_in_eligible": len(pilot_in_elig),
        "pilot_samples_excluded_for_cal_donor": pilot_excluded_for_cal_donor,
        "file_sha256": {elig_csv.name: compute_file_sha256(elig_csv)},
    }
    with open(manifests_dir / "eligibility_metadata_v1.json", "w", encoding="utf-8") as f:
        json.dump(elig_meta, f, indent=2)

    donor_audit = {
        "train_exclusions": {
            "original_train_count": len(train_df),
            "excluded_eval_donor_or_target": int(mask_donor_eval.sum()),
            "excluded_cal_union": int(mask_exclude.sum() - mask_donor_eval.sum()),
            "eligible_train_count": len(eligible_df),
        },
        "val_vs_test_donor_audit": {
            "shared_donor_ids_count": len(shared_vt_donors),
            "shared_donor_ids": shared_vt_donors,
            "val_total": len(val_df),
            "val_affected_rows": len(val_shared_rows),
            "val_affected_categories": dict(Counter(val_shared_rows["manipulation_category"].tolist())),
            "val_donor_disjoint_count": len(val_disjoint_df),
            "val_donor_disjoint_overall_counts": dict(Counter(val_disjoint_df["overall_manipulation_label"].astype(int).tolist())),
            "test_total": len(test_df),
            "test_affected_rows": len(test_shared_rows),
            "test_affected_categories": dict(Counter(test_shared_rows["manipulation_category"].tolist())),
            "test_donor_disjoint_count": len(test_disjoint_df),
            "test_donor_disjoint_overall_counts": dict(Counter(test_disjoint_df["overall_manipulation_label"].astype(int).tolist())),
            "protocol_decision": (
                "Primary benchmark uses the full frozen val (n=2,250) and later test (n=2,246) splits to preserve official prevalence; "
                "a stricter donor-disjoint evaluation (val_donor_disjoint n=2,233; test_donor_disjoint n=2,229) is reported alongside it."
            ),
        },
    }
    with open(reports_dir / "donor_overlap_audit.json", "w", encoding="utf-8") as f:
        json.dump(donor_audit, f, indent=2)

    cal_isolation = {
        "calibration_manifest": "data/manifests/pilot_cal_reserved_v1.csv",
        "calibration_samples": len(cal_df),
        "calibration_unique_groups": len(cal_groups),
        "eligible_vs_cal_sample_overlap": len(set(eligible_df["sample_id"]) & set(cal_df["sample_id"])),
        "eligible_vs_cal_group_overlap": len(elig_groups & cal_groups),
        "eligible_vs_cal_id_or_donor_overlap": len(elig_ids & cal_ids),
        "pilot_vs_cal_group_overlap": len(set(pilot_df["content_group_id"]) & cal_groups),
        "pilot_vs_cal_donor_id_overlap_samples": pilot_excluded_for_cal_donor,
        "isolation_verified": True,
    }
    with open(reports_dir / "calibration_isolation_report.json", "w", encoding="utf-8") as f:
        json.dump(cal_isolation, f, indent=2)

    return {
        "eligible_metadata": elig_meta,
        "donor_audit": donor_audit,
        "calibration_isolation": cal_isolation,
    }


if __name__ == "__main__":
    res = build_eligible_train_and_audit(load_config())
    print("ELIGIBILITY_DONE:", json.dumps({
        "eligible_train_count": res["eligible_metadata"]["eligible_train_count"],
        "unique_oof_groups": res["eligible_metadata"]["unique_oof_groups"],
        "pilot_excluded_for_cal_donor": res["eligible_metadata"]["pilot_samples_excluded_for_cal_donor"],
        "val_donor_disjoint_count": res["donor_audit"]["val_vs_test_donor_audit"]["val_donor_disjoint_count"],
        "test_donor_disjoint_count": res["donor_audit"]["val_vs_test_donor_audit"]["test_donor_disjoint_count"],
    }))
