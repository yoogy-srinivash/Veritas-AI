"""Phase A4 automated verification tests: frozen A3 candidates, clean calibration isolation,
strict donor-disjoint test protocol, GenImage audit, UFD evaluation, and Stage A inference."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from torchvision import transforms

from src.config import get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256
from src.data.eligibility import extract_donor_id
from src.data.preprocess import build_multimodal_image_transform, build_ufd_image_transform
from src.inference.stage_a_pipeline import StageAVerificationPipeline


def test_frozen_a3_candidates_checksums() -> None:
    root = get_project_root()
    reg_path = root / "checkpoints" / "frozen_stage_a_dgm4_candidates.json"
    if not reg_path.exists():
        pytest.skip("Frozen A3 candidate registry not generated yet.")

    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    expected = {"M1_ref_256_64_unscaled", "M1_reg_128_32_scaled", "M1_single_128_scaled", "M2_decision_clip"}
    assert set(reg["research_candidates"]) == expected

    for name, meta in reg["checkpoints"].items():
        ckpt_path = root / meta["checkpoint_path"]
        assert ckpt_path.exists(), f"Missing frozen checkpoint for {name}: {ckpt_path}"
        assert compute_file_sha256(ckpt_path) == meta["sha256"], f"SHA-256 mismatch for {name}"


def test_clean_calibration_and_donor_disjoint_test_isolation() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    clean_cal_path = manifests_dir / "dgm4_cal_clean_v1.csv"
    strict_test_path = manifests_dir / "dgm4_test_donor_disjoint_v1.csv"
    if not clean_cal_path.exists() or not strict_test_path.exists():
        pytest.skip("Phase A4 isolation manifests not generated yet.")

    clean_cal = load_frozen_manifest(clean_cal_path)
    pilot_df = load_frozen_manifest(manifests_dir / "pilot_train_v1.csv")
    elig_df = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_v1.csv")
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    orig_test = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv")
    strict_test = load_frozen_manifest(strict_test_path)

    # Calibration correction: 500 - 3 pilot-donor-overlapping rows = 497
    assert len(clean_cal) == 497
    excluded_ids = {"dgm4_train_574732_face_swap", "dgm4_train_1216330_face_swap&text_swap", "dgm4_train_206961_face_swap"}
    assert excluded_ids.isdisjoint(set(clean_cal["sample_id"]))

    def id_set(df: pd.DataFrame) -> set[str]:
        s = set(df["original_image_id"].astype(str))
        for p in df["image_path"].astype(str):
            d = extract_donor_id(p)
            if d is not None:
                s.add(d)
        return s

    cal_ids = id_set(clean_cal)
    assert cal_ids.isdisjoint(id_set(pilot_df))
    assert cal_ids.isdisjoint(id_set(elig_df))
    assert cal_ids.isdisjoint(id_set(val_df))
    assert cal_ids.isdisjoint(id_set(orig_test))

    # Strict donor-disjoint test protocol: 2246 - 17 shared val-test donor rows = 2229
    assert len(orig_test) == 2246
    assert len(strict_test) == 2229
    val_ids = id_set(val_df)
    strict_test_ids = id_set(strict_test)
    assert val_ids.isdisjoint(strict_test_ids)

    # Confirm test predictions were NOT evaluated in Phase A4 reports
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    protocol = json.loads((reports_dir / "donor_disjoint_test_protocol.json").read_text(encoding="utf-8"))
    assert protocol["test_predictions_accessed"] is False


def test_genimage_manifest_uniqueness_balance_and_task_separation() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    gi_path = manifests_dir / "genimage_eval_v1.csv"
    if not gi_path.exists():
        pytest.skip("GenImage manifest not yet generated.")

    df = load_frozen_manifest(gi_path)
    assert 2000 <= len(df) <= 3000
    assert df["image_sha256"].nunique() == len(df)
    assert set(df["image_origin_label"].astype(str)) == {"0", "1"}
    real_count = int((df["image_origin_label"].astype(str) == "0").sum())
    fake_count = int((df["image_origin_label"].astype(str) == "1").sum())
    assert abs(real_count - fake_count) <= 20

    # Synthetic origin must remain isolated from textual/overall misinformation labels
    assert set(df["overall_manipulation_label"].astype(str)) == {"unknown"}
    assert set(df["image_text_consistency_label"].astype(str)) == {"unknown"}

    ufd_metrics_path = Path(cfg["resolved_paths"]["reports"]) / "ufd_evaluation_metrics.json"
    assert ufd_metrics_path.exists()
    metrics = json.loads(ufd_metrics_path.read_text(encoding="utf-8"))
    assert metrics["official_threshold_0_5_raw"]["roc_auc"] > 0.80


def test_stage_a_pipeline_separation_and_caption_invariance() -> None:
    cfg = load_config()
    ufd_tf = build_ufd_image_transform()
    mm_tf = build_multimodal_image_transform("clip_crop")
    assert not any(isinstance(t, transforms.Resize) for t in ufd_tf.transforms)
    assert any(isinstance(t, transforms.Resize) for t in mm_tf.transforms)

    gi_path = Path(cfg["resolved_paths"]["manifests"]) / "genimage_eval_v1.csv"
    if not gi_path.exists():
        pytest.skip("GenImage manifest not yet generated.")

    df = load_frozen_manifest(gi_path)
    gi_root = Path(cfg["resolved_paths"]["data_processed"]) / "genimage_subset"
    fake_row = df[df["image_origin_label"].astype(str) == "1"].iloc[0]
    real_row = df[df["image_origin_label"].astype(str) == "0"].iloc[0]
    fake_img_path = gi_root / fake_row["image_path"]
    real_img_path = gi_root / real_row["image_path"]
    if not fake_img_path.exists() or not real_img_path.exists():
        pytest.skip("GenImage sample image files missing.")

    pipe = StageAVerificationPipeline(cfg=cfg, local_files_only=True)
    out_ai_disclosed = pipe.predict(
        fake_img_path,
        "AI-generated digital artwork created for visual demonstration.",
        sample_id="test_fake_disclosed",
    )
    out_misleading = pipe.predict(
        fake_img_path,
        "Genuine unedited photograph taken by a news photographer yesterday.",
        sample_id="test_fake_misleading",
    )
    out_real = pipe.predict(
        real_img_path,
        "A real photograph from ImageNet validation set.",
        sample_id="test_real",
    )

    # Synthetic-image origin probability must depend strictly on pixels, never on caption
    assert out_ai_disclosed.synthetic_image_prob_raw == out_misleading.synthetic_image_prob_raw
    assert 0.0 <= float(out_ai_disclosed.synthetic_image_prob_raw) <= 1.0
    assert 0.0 <= float(out_ai_disclosed.manipulation_prob_raw) <= 1.0
    assert -1.0 <= float(out_ai_disclosed.clip_cosine_similarity) <= 1.0
    assert out_ai_disclosed.clip_cosine_similarity != out_misleading.clip_cosine_similarity

    # Stage A must not issue hardcoded REAL/FAKE verdicts or calibrated confidences
    for out in (out_ai_disclosed, out_misleading, out_real):
        assert out.verdict is None
        assert out.calibrated_confidence is None
        assert out.explanation is None
        assert out.metadata["synthetic_origin_independent_of_caption"] is True
        assert out.metadata["ufd_feature_normalization"] == "raw_unnormalized"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
