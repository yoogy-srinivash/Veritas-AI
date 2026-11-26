"""Stage B — Backend-ready inference contract.

Provides the public-facing API surface for the VeritasAI verification system.
Callers supply a VerificationRequest and receive a VerificationResponse.

This module is the ONLY entry point that downstream application code should use.
It wraps VerificationEngine and serialises results to plain dicts/dataclasses.

Usage example::

    from src.stage_b.inference_contract import VerificationRequest, verify

    req = VerificationRequest(image_path="path/to/image.jpg", caption="Some caption.")
    resp = verify(req)
    print(resp.verdict, resp.calibrated_confidence, resp.explanation)
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.stage_b.verification_engine import VerificationEngine

# Module-level singleton engine (lazy-initialised)
_engine: VerificationEngine | None = None


def _get_engine() -> VerificationEngine:
    global _engine
    if _engine is None:
        _engine = VerificationEngine()
    return _engine


# ── Request / Response dataclasses ───────────────────────────────────────────

@dataclass
class VerificationRequest:
    """Input contract for a single verification call.

    Provide exactly one of image_path or image_base64.
    caption may be None; the engine will treat missing captions as UNCERTAIN.
    """
    image_path: str | None = None
    image_base64: str | None = None
    caption: str | None = None
    sample_id: str | None = None


@dataclass
class VerificationResponse:
    """Output contract returned by verify().

    All probability fields are calibrated values in [0, 1].
    Raw (pre-calibration) values are also provided for diagnostics.
    """
    # Core decision
    verdict: str                    # "REAL" | "FAKE" | "UNCERTAIN"
    calibrated_confidence: float | None = None   # primary decision score
    explanation: str = ""
    uncertainty_reasons: list[str] = field(default_factory=list)

    # Detector outputs (calibrated)
    manipulation_score_calibrated: float | None = None
    manipulation_score_raw: float | None = None
    manipulation_types: dict[str, float] | None = None   # type -> prob
    synthetic_score_calibrated: float | None = None
    synthetic_score_raw: float | None = None
    consistency_score_calibrated: float | None = None
    consistency_score_raw: float | None = None

    # Localization
    bbox_evidence: list[float] | None = None      # [x1, y1, x2, y2] pixels
    token_evidence: list[dict] | None = None       # [{token, prob}, ...]

    # Metadata
    processing_time_ms: float = 0.0
    model_availability: dict[str, str] = field(default_factory=dict)
    sample_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ── Public API ────────────────────────────────────────────────────────────────

def verify(request: VerificationRequest) -> VerificationResponse:
    """Run verification on a single request.

    Handles base64 images by writing to a temporary file.
    Returns VerificationResponse with UNCERTAIN verdict on any error.
    """
    engine = _get_engine()

    # Resolve image path
    img_path: Path | None = None
    _tmp_file: Path | None = None

    if request.image_path is not None:
        img_path = Path(request.image_path)

    elif request.image_base64 is not None:
        # Decode and write to temp file
        try:
            img_bytes = base64.b64decode(request.image_base64)
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            tmp.write(img_bytes)
            tmp.close()
            _tmp_file = Path(tmp.name)
            img_path = _tmp_file
        except Exception as e:
            return VerificationResponse(
                verdict="UNCERTAIN",
                explanation=f"Failed to decode base64 image: {e}",
                uncertainty_reasons=[f"Image decoding error: {type(e).__name__}"],
                sample_id=request.sample_id,
            )

    try:
        result = engine.predict(
            image_path=img_path,
            caption=request.caption,
            sample_id=request.sample_id,
        )
    finally:
        if _tmp_file is not None:
            _tmp_file.unlink(missing_ok=True)

    # Build calibrated_confidence = manipulation score (primary signal)
    cal_conf = result.manipulation_score_calibrated

    return VerificationResponse(
        verdict=result.verdict,
        calibrated_confidence=cal_conf,
        explanation=result.explanation,
        uncertainty_reasons=result.uncertainty_reasons,
        manipulation_score_calibrated=result.manipulation_score_calibrated,
        manipulation_score_raw=result.manipulation_score_raw,
        manipulation_types=result.manipulation_types,
        synthetic_score_calibrated=result.synthetic_score_calibrated,
        synthetic_score_raw=result.synthetic_score_raw,
        consistency_score_calibrated=result.consistency_score_calibrated,
        consistency_score_raw=result.consistency_score_raw,
        bbox_evidence=result.bbox_evidence,
        token_evidence=result.token_evidence,
        processing_time_ms=result.processing_time_ms,
        model_availability=result.model_availability,
        sample_id=result.sample_id,
    )
