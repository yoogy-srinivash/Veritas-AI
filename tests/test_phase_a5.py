"""Phase A5 automated verification tests: NewsCLIPpings acquisition & zero leakage,
C0-C2 & unimodal controls, Stage A unified inference task separation, and graceful failure handling."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.config import get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256, normalize_caption_for_dedup
from src.data.eligibility import extract_donor_id
from src.inference.stage_a_pipeline import StageAVerificationPipeline


def test_preserved_phase_a4_and_locked_test_untouched() -> None:
    root = get_project_root()
    reports = root / "reports"
    dgm4_proto = json.loads((reports / "donor_disjoint_test_protocol.json").read_text(encoding="utf-8"))
    assert dgm4_proto["test_predictions_accessed"] is False

    nc_metrics_path = reports / "newsclippings_metrics.json"
    if not nc_metrics_path.exists():
        pytest.skip("NewsCLIPpings metrics not generated yet.")
    nc_metrics = json.loads(nc_metrics_path.read_text(encoding="utf-8"))
    assert nc_metrics["test_partition_reserved_untouched"] is True

    # Confirm frozen candidate checksums unchanged
    reg = json.loads((root / "checkpoints" / "frozen_stage_a_dgm4_candidates.json").read_text(encoding="utf-8"))
    for name, meta in reg["checkpoints"].items():
        assert compute_file_sha256(root / meta["checkpoint_path"]) == meta["sha256"], f"Altered checkpoint {name}"


def test_newsclippings_manifests_balance_and_zero_leakage() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    nc_files = {p: manifests_dir / f"newsclippings_{p}_v1.csv" for p in ("train", "val", "cal", "test")}
    if not all(f.exists() for f in nc_files.values()):
        pytest.skip("NewsCLIPpings manifests not generated yet.")

    dfs = {p: load_frozen_manifest(f) for p, f in nc_files.items()}
    total_pairs = sum(len(df) for df in dfs.values())
    assert 2000 <= total_pairs <= 3000

    # Check partition balance, unknown DGM4 manipulation labels, and diversity of negative methods
    all_neg_methods = set()
    for p, df in dfs.items():
        assert len(df) >= 300
        y = df["image_text_consistency_label"].astype(int)
        assert abs(int((y == 0).sum()) - int((y == 1).sum())) <= 5
        assert set(df["overall_manipulation_label"].astype(str)) == {"unknown"}
        all_neg_methods |= set(df.loc[y == 1, "manipulation_category"].astype(str))
    assert {"person_sbert_text_text", "scene_resnet_place", "semantics_clip_text_image", "semantics_clip_text_text"} <= all_neg_methods

    # Zero cross-partition overlap across group, image ID, caption ID, sha256, phash, normalized caption
    def key_sets(df: pd.DataFrame) -> dict[str, set[str]]:
        return {
            "group": set(df["content_group_id"].astype(str)),
            "img_id": set(df["original_image_id"].astype(str)),
            "cap_id": set(df["original_caption_id"].astype(str)),
            "sha": set(df["image_sha256"].astype(str)),
            "phash": set(df["perceptual_hash"].astype(str)),
            "cap": {normalize_caption_for_dedup(c) for c in df["caption"].tolist()},
        }

    ksets = {p: key_sets(df) for p, df in dfs.items()}
    parts = list(dfs.keys())
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i], parts[j]
            for k in ksets[a]:
                assert ksets[a][k].isdisjoint(ksets[b][k]), f"Overlap on {k} between {a} and {b}"

    # Zero DGM4 and VERITE overlap per audited leakage report & live cross-check
    leak = json.loads((reports_dir / "newsclippings_leakage_audit.json").read_text(encoding="utf-8"))
    assert leak["leakage_free"] is True
    assert leak["dgm4_id_overlap_count"] == 0
    assert leak["dgm4_sha256_overlap_count"] == 0
    assert leak["verite_norm_caption_overlap_count"] == 0

    nc_all_ids = set().union(*(ksets[p]["img_id"] | ksets[p]["cap_id"] for p in parts))
    for dgm4_name in ("dgm4_val_dgm4_v1.csv", "dgm4_cal_clean_v1.csv", "dgm4_test_dgm4_v1.csv", "dgm4_eligible_train_v1.csv", "pilot_train_v1.csv"):
        d_df = load_frozen_manifest(manifests_dir / dgm4_name)
        d_ids = set(d_df["original_image_id"].astype(str))
        for ip in d_df["image_path"].astype(str):
            did = extract_donor_id(ip)
            if did is not None:
                d_ids.add(did)
        assert nc_all_ids.isdisjoint(d_ids), f"ID overlap with {dgm4_name}"


def test_newsclippings_models_and_unimodal_controls() -> None:
    cfg = load_config()
    metrics_path = Path(cfg["resolved_paths"]["reports"]) / "newsclippings_metrics.json"
    if not metrics_path.exists():
        pytest.skip("NewsCLIPpings training metrics not generated yet.")

    m = json.loads(metrics_path.read_text(encoding="utf-8"))["models"]
    # Unimodal controls must stay near chance (no shortcut leakage)
    assert 0.44 <= m["Uni_image_only_lr"]["roc_auc"] <= 0.56
    assert 0.44 <= m["Uni_text_only_lr"]["roc_auc"] <= 0.56
    # Dedicated consistency models must substantially outperform both unimodal controls and cross-task DGM4
    assert m["C0_clip_cosine_dev_thresh"]["roc_auc"] >= 0.85
    assert m["C2_mlp_128_scaled"]["roc_auc"] >= 0.80
    assert m["C0_clip_cosine_dev_thresh"]["roc_auc"] > m["Diagnostic_DGM4_M1_reg_cross_task"]["roc_auc"] + 0.08


def test_extended_stage_a_pipeline_task_separation_and_missing_handling() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    nc_val_path = manifests_dir / "newsclippings_val_v1.csv"
    gi_path = manifests_dir / "genimage_eval_v1.csv"
    if not nc_val_path.exists() or not gi_path.exists():
        pytest.skip("Required manifests missing.")

    nc_val = load_frozen_manifest(nc_val_path)
    gi_df = load_frozen_manifest(gi_path)
    nc_root = Path(cfg["resolved_paths"]["data_processed"]) / "newsclippings_subset"
    gi_root = Path(cfg["resolved_paths"]["data_processed"]) / "genimage_subset"

    row_match = nc_val[nc_val["image_text_consistency_label"].astype(str) == "0"].iloc[0]
    row_other = nc_val[nc_val["image_text_consistency_label"].astype(str) == "0"].iloc[-1]
    img_a = nc_root / str(row_match["image_path"])
    img_b = gi_root / str(gi_df[gi_df["image_origin_label"].astype(str) == "1"].iloc[0]["image_path"])
    cap_a = str(row_match["caption"])
    cap_b = str(row_other["caption"])

    pipe = StageAVerificationPipeline(cfg=cfg, local_files_only=True)
    out_aa = pipe.predict(img_a, cap_a, sample_id="aa")
    out_ab = pipe.predict(img_a, cap_b, sample_id="ab")
    out_ba = pipe.predict(img_b, cap_a, sample_id="ba")

    # Independent task outputs exposed and valid
    for out in (out_aa, out_ab, out_ba):
        assert out.verdict is None
        assert out.calibrated_confidence is None
        assert out.explanation is None
        assert out.image_text_mismatch_prob_raw is not None
        assert 0.0 <= out.image_text_mismatch_prob_raw <= 1.0
        assert all(v in {"ok", "loaded"} for v in out.model_status.values())

    # Modality invariance guarantees
    assert out_aa.synthetic_image_prob_raw == out_ab.synthetic_image_prob_raw
    assert out_aa.visual_manipulation_prob_raw == out_ab.visual_manipulation_prob_raw
    assert out_aa.textual_manipulation_prob_raw == out_ba.textual_manipulation_prob_raw
    # Cross-modal sensitivity
    assert out_ab.image_text_mismatch_prob_raw > out_aa.image_text_mismatch_prob_raw
    assert out_ab.clip_cosine_similarity < out_aa.clip_cosine_similarity

    # Explicit handling of missing/invalid image or missing caption (never fabricate scores)
    out_no_cap = pipe.predict(img_a, "", sample_id="no_cap")
    assert out_no_cap.synthetic_image_prob_raw == out_aa.synthetic_image_prob_raw
    assert out_no_cap.visual_manipulation_prob_raw == out_aa.visual_manipulation_prob_raw
    assert out_no_cap.textual_manipulation_prob_raw is None
    assert out_no_cap.manipulation_prob_raw is None
    assert out_no_cap.image_text_mismatch_prob_raw is None
    assert out_no_cap.clip_cosine_similarity is None
    assert out_no_cap.model_status["image_text_consistency"].startswith("skipped:")

    out_bad_img = pipe.predict(Path("D:/VeritasAI/nonexistent_missing_img.jpg"), cap_a, sample_id="bad_img")
    assert out_bad_img.synthetic_image_prob_raw is None
    assert out_bad_img.visual_manipulation_prob_raw is None
    assert out_bad_img.manipulation_prob_raw is None
    assert out_bad_img.image_text_mismatch_prob_raw is None
    assert out_bad_img.textual_manipulation_prob_raw == out_aa.textual_manipulation_prob_raw
    assert out_bad_img.model_status["synthetic_image"].startswith("skipped:")

    # Explicit missing-checkpoint handling (no score fabrication)
    pipe_missing = StageAVerificationPipeline(
        cfg=cfg,
        backbone=pipe.backbone,
        checkpoint_overrides={"consistency": Path("D:/VeritasAI/checkpoints/does_not_exist.joblib")},
    )
    out_miss = pipe_missing.predict(img_a, cap_a, sample_id="miss_ckpt")
    assert out_miss.image_text_mismatch_prob_raw is None
    assert out_miss.model_status["image_text_consistency"] == "missing_checkpoint"
    assert out_miss.synthetic_image_prob_raw == out_aa.synthetic_image_prob_raw

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
