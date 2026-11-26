"""Phase A4 Steps 1 & 2: Freeze DGM4 Stage A candidates, fix calibration donor overlap,
and establish strict donor-disjoint test evaluation protocol (without evaluating test).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256
from src.data.eligibility import extract_donor_id


def freeze_dgm4_candidates(cfg: dict[str, Any]) -> dict[str, Any]:
    """Record immutable metadata, SHA-256 checksums, and val metrics for A3 DGM4 candidates."""
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])

    with open(reports_dir / "main_metrics.json", "r", encoding="utf-8") as f:
        main_metrics = json.load(f)
    with open(manifests_dir / "eligibility_metadata_v1.json", "r", encoding="utf-8") as f:
        elig_meta = json.load(f)

    candidate_files = {
        "M1_ref_256_64_unscaled": ckpt_dir / "main_M1_ref_256_64_unscaled.pt",
        "M1_reg_128_32_scaled": ckpt_dir / "main_M1_reg_128_32_scaled.pt",
        "M1_single_128_scaled": ckpt_dir / "main_M1_single_128_scaled.pt",
        "M2_decision_clip": ckpt_dir / "main_m2_decision_clip.joblib",
        "B1_tfidf_lr": ckpt_dir / "main_b1_tfidf_lr.joblib",
        "B2_clip_text_lr": ckpt_dir / "main_b2_clip_text_lr.joblib",
        "B3_clip_image_lr": ckpt_dir / "main_b3_clip_image_lr.joblib",
        "aux_visual_lr": ckpt_dir / "main_aux_visual_lr.joblib",
        "aux_textual_lr": ckpt_dir / "main_aux_textual_lr.joblib",
    }

    frozen_entries: dict[str, Any] = {}
    for name, path in candidate_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen candidate checkpoint: {path}")
        sha = compute_file_sha256(path)
        if name in main_metrics["models"]:
            val_summary = main_metrics["models"][name]["overall"]
            extra = {
                k: v
                for k, v in main_metrics["models"][name].items()
                if k in ("selected_C", "seed_used", "multi_seed_mean_macro_f1", "features", "coefficients", "intercept")
            }
        else:
            val_summary = main_metrics["auxiliary_task_heads"][name]["overall"]
            extra = {"target": main_metrics["auxiliary_task_heads"][name]["target"]}

        frozen_entries[name] = {
            "checkpoint_path": str(path.relative_to(Path(cfg["project_root"]))),
            "sha256": sha,
            "size_bytes": path.stat().st_size,
            "preprocess_variant": "clip_crop",
            "backbone_id": cfg["models"]["clip"]["backbone_id"],
            "val_metrics": val_summary,
            **extra,
        }

    bundle = {
        "frozen_stage": "A3_candidates_frozen_in_A4",
        "eligible_train_manifest_sha256": elig_meta["file_sha256"]["dgm4_eligible_train_v1.csv"],
        "eligible_train_count": elig_meta["eligible_train_count"],
        "research_candidates": ["M1_ref_256_64_unscaled", "M1_reg_128_32_scaled", "M1_single_128_scaled", "M2_decision_clip"],
        "checkpoints": frozen_entries,
    }
    out_path = ckpt_dir / "frozen_stage_a_dgm4_candidates.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    return bundle


def fix_calibration_and_define_test_protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    """Remove pilot-donor overlaps from calibration reserve and freeze donor-disjoint test protocol."""
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])

    pilot_df = load_frozen_manifest(manifests_dir / "pilot_train_v1.csv")
    elig_df = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_v1.csv")
    cal_df = load_frozen_manifest(manifests_dir / "pilot_cal_reserved_v1.csv")
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    test_df = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv")

    def id_set(df: pd.DataFrame) -> set[str]:
        s = set(df["original_image_id"].astype(str))
        for p in df["image_path"].astype(str):
            d = extract_donor_id(p)
            if d is not None:
                s.add(d)
        return s

    train_union_ids = id_set(pilot_df) | id_set(elig_df)
    train_union_groups = set(pilot_df["content_group_id"]) | set(elig_df["content_group_id"])
    eval_ids = id_set(val_df) | id_set(test_df)
    eval_groups = set(val_df["content_group_id"]) | set(test_df["content_group_id"])

    cal_donors = [extract_donor_id(p) for p in cal_df["image_path"].astype(str)]
    cal_df = cal_df.copy()
    cal_df["donor_id"] = cal_donors

    # Identify any calibration record overlapping pilot_train, eligible_train, val, or test
    bad_mask = (
        cal_df["content_group_id"].isin(train_union_groups | eval_groups)
        | cal_df["original_image_id"].isin(train_union_ids | eval_ids)
        | (cal_df["donor_id"].notna() & cal_df["donor_id"].isin(train_union_ids | eval_ids))
    )
    excluded_cal = cal_df[bad_mask].copy()
    clean_cal = cal_df[~bad_mask].drop(columns=["donor_id"]).reset_index(drop=True)

    # Assert strict disjointness of clean calibration reserve against all train & eval partitions
    clean_cal_ids = id_set(clean_cal)
    clean_cal_groups = set(clean_cal["content_group_id"])
    assert len(clean_cal_groups & (train_union_groups | eval_groups)) == 0
    assert len(clean_cal_ids & (train_union_ids | eval_ids)) == 0
    assert len(set(clean_cal["sample_id"]) & (set(pilot_df["sample_id"]) | set(elig_df["sample_id"]))) == 0

    clean_cal_path = manifests_dir / "dgm4_cal_clean_v1.csv"
    clean_cal.to_csv(clean_cal_path, index=False)

    cal_report = {
        "original_calibration_manifest": "data/manifests/pilot_cal_reserved_v1.csv",
        "original_calibration_count": len(cal_df),
        "excluded_for_pilot_donor_overlap_count": int(bad_mask.sum()),
        "excluded_records": excluded_cal[["sample_id", "manipulation_category", "original_image_id", "donor_id", "content_group_id"]].to_dict(orient="records"),
        "clean_calibration_manifest": "data/manifests/dgm4_cal_clean_v1.csv",
        "clean_calibration_sha256": compute_file_sha256(clean_cal_path),
        "clean_calibration_count": len(clean_cal),
        "clean_calibration_overall_counts": dict(Counter(clean_cal["overall_manipulation_label"].astype(int).tolist())),
        "clean_calibration_category_counts": dict(Counter(clean_cal["manipulation_category"].tolist())),
        "zero_overlap_with_pilot_eligible_val_test": True,
    }
    with open(reports_dir / "calibration_isolation_correction_report.json", "w", encoding="utf-8") as f:
        json.dump(cal_report, f, indent=2)

    # Define strict donor-disjoint test evaluation manifest (metadata-only; zero predictions accessed)
    with open(reports_dir / "donor_overlap_audit.json", "r", encoding="utf-8") as f:
        donor_audit = json.load(f)
    shared_vt_donors = set(donor_audit["val_vs_test_donor_audit"]["shared_donor_ids"])

    test_donors = [extract_donor_id(p) for p in test_df["image_path"].astype(str)]
    disjoint_mask = pd.Series([d not in shared_vt_donors for d in test_donors], index=test_df.index)
    test_disjoint_df = test_df[disjoint_mask].reset_index(drop=True)
    test_excluded_df = test_df[~disjoint_mask].reset_index(drop=True)

    test_disjoint_path = manifests_dir / "dgm4_test_donor_disjoint_v1.csv"
    test_disjoint_df.to_csv(test_disjoint_path, index=False)

    test_protocol = {
        "original_test_manifest": "data/manifests/dgm4_test_dgm4_v1.csv",
        "original_test_count": len(test_df),
        "original_test_overall_counts": dict(Counter(test_df["overall_manipulation_label"].astype(int).tolist())),
        "shared_val_test_donor_ids": sorted(shared_vt_donors),
        "excluded_from_strict_test_count": len(test_excluded_df),
        "excluded_categories": dict(Counter(test_excluded_df["manipulation_category"].tolist())),
        "strict_donor_disjoint_test_manifest": "data/manifests/dgm4_test_donor_disjoint_v1.csv",
        "strict_donor_disjoint_test_sha256": compute_file_sha256(test_disjoint_path),
        "strict_donor_disjoint_test_count": len(test_disjoint_df),
        "strict_donor_disjoint_overall_counts": dict(Counter(test_disjoint_df["overall_manipulation_label"].astype(int).tolist())),
        "strict_donor_disjoint_category_counts": dict(Counter(test_disjoint_df["manipulation_category"].tolist())),
        "test_predictions_accessed": False,
        "protocol_note": (
            "Original dgm4_test_dgm4_v1.csv (2,246) is preserved unaltered for benchmark continuity; "
            "dgm4_test_donor_disjoint_v1.csv (2,229) removes the 17 rows sharing face-swap donor IDs with val. "
            "Neither subset removes samples based on predictions or difficulty."
        ),
    }
    with open(reports_dir / "donor_disjoint_test_protocol.json", "w", encoding="utf-8") as f:
        json.dump(test_protocol, f, indent=2)

    return {"cal_report": cal_report, "test_protocol": test_protocol}


if __name__ == "__main__":
    cfg = load_config()
    fr = freeze_dgm4_candidates(cfg)
    iso = fix_calibration_and_define_test_protocol(cfg)
    print("FREEZE_AND_ISOLATION_DONE:", json.dumps({
        "frozen_candidates": fr["research_candidates"],
        "clean_cal_count": iso["cal_report"]["clean_calibration_count"],
        "strict_test_count": iso["test_protocol"]["strict_donor_disjoint_test_count"],
    }))
