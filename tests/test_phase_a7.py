"""Phase A7 verification tests: HAMMER integration and final simplified architecture."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.config import get_project_root, load_config
from src.inference.stage_a_pipeline import StageAVerificationPipeline

ROOT = get_project_root()


def test_hammer_repo_and_checkpoint_present() -> None:
    repo_dir = ROOT / "third_party" / "MultiModal-DeepFake"
    assert (repo_dir / "models" / "HAMMER.py").exists()
    assert (repo_dir / "LICENSE").exists()

    ckpt = ROOT / "checkpoints" / "HAMMER_checkpoint_best.pth"
    if not ckpt.exists():
        pytest.skip("HAMMER_checkpoint_best.pth not present yet.")
    assert ckpt.stat().st_size == 3725369148


def test_phase_a7_pipeline_simplified_components_only() -> None:
    cfg = load_config()
    ckpt = ROOT / "checkpoints" / "HAMMER_checkpoint_best.pth"
    if not ckpt.exists():
        pytest.skip("HAMMER_checkpoint_best.pth not present yet.")

    pipe = StageAVerificationPipeline(cfg=cfg, preset="phase_a7", local_files_only=True)

    # Active simplified architecture: ONLY HAMMER + shared CLIP + A6_Syn + C0_cosine
    assert pipe.hammer is not None
    assert pipe.backbone is not None
    assert pipe.syn_a6_model is not None
    assert pipe.consistency_c0_lr is not None

    # Redundant Phase A0-A6 heads must NOT be loaded in phase_a7
    assert pipe.ufd_head is None
    assert pipe.aux_visual_head is None
    assert pipe.aux_textual_head is None
    assert pipe.deberta_frozen_model is None
    assert pipe.deberta_ft_head is None
    assert pipe.deberta_mlp_model is None
    assert pipe.m1_model is None
    assert pipe.m2_model is None

    img = Image.new("RGB", (256, 256), color=(120, 140, 160))
    out = pipe.predict(img, "A news photograph of a person speaking at a podium.", sample_id="a7_smoke")
    assert out.model_status["hammer"] == "loaded"
    assert out.model_status["overall_manipulation"] == "ok"
    assert out.model_status["synthetic_image"] == "ok"
    assert out.model_status["image_text_consistency"] == "ok"
    assert out.manipulation_prob_raw is not None and 0.0 <= out.manipulation_prob_raw <= 1.0
    assert out.synthetic_image_prob_raw is not None and 0.0 <= out.synthetic_image_prob_raw <= 1.0
    assert out.clip_cosine_similarity is not None
    assert out.manipulation_type_probs is not None
    assert set(out.manipulation_type_probs.keys()) == {
        "face_swap",
        "face_attribute",
        "text_swap",
        "text_attribute",
    }
    assert out.predicted_bbox_xyxy is not None and len(out.predicted_bbox_xyxy) == 4
    assert out.predicted_manipulated_tokens is not None

    # Stage B reserved fields must remain None
    assert out.verdict is None
    assert out.calibrated_confidence is None
    assert out.explanation is None


def test_phase_a7_missing_input_handling() -> None:
    cfg = load_config()
    ckpt = ROOT / "checkpoints" / "HAMMER_checkpoint_best.pth"
    if not ckpt.exists():
        pytest.skip("HAMMER_checkpoint_best.pth not present yet.")

    pipe = StageAVerificationPipeline(cfg=cfg, preset="phase_a7", local_files_only=True)
    out_no_txt = pipe.predict(Image.new("RGB", (128, 128)), "", sample_id="a7_no_txt")
    assert out_no_txt.synthetic_image_prob_raw is not None
    assert out_no_txt.manipulation_prob_raw is None
    assert out_no_txt.model_status["overall_manipulation"].startswith("skipped:")

    out_no_img = pipe.predict(None, "Sample caption text", sample_id="a7_no_img")
    assert out_no_img.synthetic_image_prob_raw is None
    assert out_no_img.manipulation_prob_raw is None
    assert out_no_img.model_status["overall_manipulation"].startswith("skipped:")


def test_phase_a7_reports_present_and_valid() -> None:
    corr_path = ROOT / "reports" / "a7_evaluation_corrections.json"
    assert corr_path.exists()
    corr = json.loads(corr_path.read_text(encoding="utf-8"))
    assert corr["genimage_unseen_split_verification"]["sha256_overlap"] == 0
    assert corr["genimage_unseen_split_verification"]["id_overlap"] == 0
    assert "a6_synthetic_detector_blur_and_resize_degradation" in corr

    val_report = ROOT / "reports" / "a7_hammer_validation_report.json"
    if val_report.exists():
        rep = json.loads(val_report.read_text(encoding="utf-8"))
        assert rep["checkpoint"]["is_trained_hammer_not_albef"] is True
        assert rep["training_overlap_note"]["dgm4_val_dgm4_v1_overlap_with_official_train_json"] == 0
        assert rep["training_overlap_note"]["dgm4_test_dgm4_v1_overlap_with_official_train_json"] == 0
