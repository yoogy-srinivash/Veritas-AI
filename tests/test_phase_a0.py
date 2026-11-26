"""Phase A0 automated verification tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import detect_runtime_environment, get_project_root, load_config
from src.data.schema import (
    SUPPORTED_DGM4_CATEGORIES,
    UNKNOWN,
    UnifiedManifestRecord,
    build_dgm4_manifest_record,
    masked_label_mask,
    parse_dgm4_labels,
)
from src.inference.contracts import StageAInferenceOutput
from src.models.ufd_detector import UniversalFakeDetectHead


def test_repository_structure_and_isolation() -> None:
    root = get_project_root()
    expected_dirs = [
        "data/raw",
        "data/processed",
        "data/manifests",
        "data/cache",
        "notebooks",
        "src/data",
        "src/models",
        "src/training",
        "src/evaluation",
        "src/inference",
        "checkpoints",
        "configs",
        "tests",
        "reports",
        "docs",
    ]
    for rel in expected_dirs:
        assert (root / rel).is_dir(), f"Missing directory: {rel}"

    for doc in [
        "docs/ARCHITECTURE.md",
        "docs/DATASET_AUDIT.md",
        "docs/LABEL_SCHEMA.md",
        "docs/EXPERIMENT_PROTOCOL.md",
        "docs/PROGRESS.md",
    ]:
        assert (root / doc).is_file(), f"Missing doc: {doc}"


def test_config_and_runtime_environment() -> None:
    cfg = load_config()
    assert cfg["models"]["clip"]["backbone_id"] == "openai/clip-vit-large-patch14"
    assert cfg["models"]["clip"]["max_text_tokens"] == 77
    assert cfg["models"]["clip"]["freeze_encoders"] is True
    assert Path(cfg["resolved_paths"]["manifests"]).name == "manifests"

    env = detect_runtime_environment()
    assert env.cpu_count >= 1
    assert env.device in ("cpu", "cuda")


@pytest.mark.parametrize(
    ("fake_cls", "exp_visual", "exp_textual", "exp_overall", "exp_origin"),
    [
        ("orig", 0, 0, 0, 0),
        ("face_swap", 1, 0, 1, UNKNOWN),
        ("face_attribute", 1, 0, 1, UNKNOWN),
        ("text_swap", 0, 1, 1, 0),
        ("text_attribute", 0, 1, 1, 0),
        ("face_swap&text_swap", 1, 1, 1, UNKNOWN),
        ("face_swap&text_attribute", 1, 1, 1, UNKNOWN),
        ("face_attribute&text_swap", 1, 1, 1, UNKNOWN),
        ("face_attribute&text_attribute", 1, 1, 1, UNKNOWN),
    ],
)
def test_all_dgm4_manipulation_categories(
    fake_cls: str,
    exp_visual: int,
    exp_textual: int,
    exp_overall: int,
    exp_origin: int | str,
) -> None:
    labels = parse_dgm4_labels(fake_cls)
    assert labels["visual_manipulation_label"] == exp_visual
    assert labels["textual_manipulation_label"] == exp_textual
    assert labels["overall_manipulation_label"] == exp_overall
    assert labels["image_origin_label"] == exp_origin
    assert labels["image_text_consistency_label"] == UNKNOWN


def test_dgm4_manifest_record_preserves_unknowns() -> None:
    assert len(SUPPORTED_DGM4_CATEGORIES) == 9
    sample = {
        "id": 463338,
        "image": "DGM4/origin/guardian/0815/137.jpg",
        "text": "Prince Philip and the Queen wait to greet Jacob Zuma.",
        "fake_cls": "text_swap",
    }
    rec = build_dgm4_manifest_record(sample, split="val")
    assert rec.visual_manipulation_label == 0
    assert rec.textual_manipulation_label == 1
    assert rec.overall_manipulation_label == 1
    assert rec.image_origin_label == 0
    assert rec.image_text_consistency_label == UNKNOWN
    assert rec.annotation_availability["image_text_consistency"] is False
    assert rec.generator_name == "real:guardian"


def test_unknown_labels_never_become_negative_and_mask_works() -> None:
    mask = masked_label_mask([0, 1, UNKNOWN, 0, UNKNOWN])
    assert mask == [True, True, False, True, False]

    with pytest.raises(ValueError):
        UnifiedManifestRecord(
            sample_id="bad",
            dataset_source="DGM4",
            dataset_version="v1",
            image_path="x.jpg",
            caption="test",
            original_image_id="1",
            original_caption_id="1",
            content_group_id="g1",
            image_origin_label=-1,  # invalid: must use UNKNOWN, not -1
            visual_manipulation_label=0,
            textual_manipulation_label=0,
            overall_manipulation_label=0,
            image_text_consistency_label=UNKNOWN,
            manipulation_category="orig",
            generator_name="real",
        )


def test_ufd_head_loads_and_runs_on_synthetic_features() -> None:
    weights_path = get_project_root() / "checkpoints" / "ufd_fc_weights.pth"
    if not weights_path.exists():
        pytest.skip("ufd_fc_weights.pth not present in checkpoints/")

    head = UniversalFakeDetectHead.from_pretrained(weights_path, device="cpu")
    dummy_features = torch.randn(4, 768)
    probs = head.predict_proba(dummy_features)
    assert probs.shape == (4,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_stage_a_inference_contract_defaults() -> None:
    out = StageAInferenceOutput(
        sample_id="s1",
        manipulation_prob_raw=0.42,
        synthetic_image_prob_raw=0.11,
        clip_cosine_similarity=0.28,
    )
    assert out.verdict is None
    assert out.calibrated_confidence is None
