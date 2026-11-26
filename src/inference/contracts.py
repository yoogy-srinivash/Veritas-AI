"""Stage A inference output interfaces.

Preserves explicit separation between task-specific model scores (overall dataset
manipulation, synthetic image origin, visual manipulation, textual manipulation,
image-text mismatch, CLIP cosine similarity), per-head availability/status, and
future Stage B calibrated confidence, uncertainty handling, and plain-English
explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageAInferenceOutput:
    """Task-separated model predictions emitted during Stage A."""

    sample_id: str | None
    manipulation_prob_raw: float | None
    synthetic_image_prob_raw: float | None
    clip_cosine_similarity: float | None
    visual_manipulation_prob_raw: float | None = None
    textual_manipulation_prob_raw: float | None = None
    image_text_mismatch_prob_raw: float | None = None
    manipulation_type_probs: dict[str, float] | None = None
    predicted_bbox_xyxy: list[float] | None = None
    predicted_bbox_norm_xyxy: list[float] | None = None
    predicted_manipulated_tokens: list[dict[str, Any]] | None = None
    model_status: dict[str, str] = field(default_factory=dict)
    # Reserved for Stage B calibration and evidence-based decision rules:
    calibrated_confidence: float | None = None
    verdict: str | None = None
    explanation: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
