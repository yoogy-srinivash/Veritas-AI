"""Stage B — Unified Verification Engine.

Wraps the frozen Phase A7 inference pipeline with:
  - Calibrated confidence scores (temperature scaling / Platt scaling)
  - Three-way verdict: REAL | FAKE | UNCERTAIN
  - Deterministic explanation templates (no LLM)
  - Evidence-based localization references (bbox, tokens)
  - Graceful handling of missing inputs / unavailable models

Decision logic is fully determined by the frozen calibration parameters
in checkpoints/stage_b_calibration.json.  No test-set information is
used here.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.config import load_config
from src.inference.stage_a_pipeline import StageAVerificationPipeline

CAL_PARAMS_PATH = ROOT / "checkpoints" / "stage_b_calibration.json"

# ── Default fallback calibration params (before calibration is run) ──────────
_DEFAULT_PARAMS: dict[str, Any] = {
    "hammer_temperature": 1.0,
    "hammer_manip_threshold": 0.50,
    "hammer_manip_abstain_low": 0.30,
    "hammer_manip_abstain_high": 0.65,
    "syn_platt_coef": 1.0,
    "syn_platt_intercept": 0.0,
    "syn_abstain_low": 0.25,
    "syn_abstain_high": 0.75,
    "cons_platt_coef": 1.0,
    "cons_platt_intercept": 0.0,
    "cons_mismatch_threshold": 0.55,
}

Verdict = str  # "REAL" | "FAKE" | "UNCERTAIN"


@dataclass
class VerificationResult:
    # Core verdict
    verdict: Verdict  # "REAL" | "FAKE" | "UNCERTAIN"
    uncertainty_reasons: list[str] = field(default_factory=list)

    # Calibrated probabilities (None if model unavailable)
    manipulation_score_calibrated: float | None = None
    manipulation_score_raw: float | None = None
    manipulation_types: dict[str, float] | None = None

    synthetic_score_calibrated: float | None = None
    synthetic_score_raw: float | None = None

    consistency_score_calibrated: float | None = None
    consistency_score_raw: float | None = None

    # Localization evidence (user-facing, suppressed when out-of-scope)
    bbox_evidence: list[float] | None = None      # [x1, y1, x2, y2] pixels
    token_evidence: list[dict] | None = None       # [{token, prob}, ...]

    # Applicability & preserved raw localization (for Technical Details)
    consistency_applicable: bool = True
    localization_applicable: bool = True
    raw_bbox_evidence: list[float] | None = None

    # Explanation
    explanation: str = ""

    # Performance
    processing_time_ms: float = 0.0
    model_availability: dict[str, str] = field(default_factory=dict)

    # Sample identity (for logging)
    sample_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _platt_apply(raw_p: float, coef: float, intercept: float) -> float:
    logit = coef * raw_p + intercept
    return _sigmoid(logit)


def _temperature_apply(raw_p: float, T: float) -> float:
    raw_p = float(np.clip(raw_p, 1e-7, 1 - 1e-7))
    logit = float(np.log(raw_p / (1 - raw_p)))
    return _sigmoid(logit / max(T, 1e-6))


class VerificationEngine:
    """Calibrated multimodal content verification engine (Stage B, Phase A7 architecture).

    Parameters
    ----------
    cal_params_path:
        Path to stage_b_calibration.json produced by calibrate.py.
        Falls back to identity calibration if file is absent.
    local_files_only:
        Passed to StageAVerificationPipeline; set True to avoid any HF network calls.
    """

    def __init__(
        self,
        cal_params_path: Path | str = CAL_PARAMS_PATH,
        local_files_only: bool = True,
    ) -> None:
        # Load calibration params
        cal_path = Path(cal_params_path)
        if cal_path.exists():
            self._params: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8"))
            self._cal_loaded = True
        else:
            self._params = dict(_DEFAULT_PARAMS)
            self._cal_loaded = False

        # Load frozen inference pipeline
        cfg = load_config()
        self._pipe = StageAVerificationPipeline(
            cfg=cfg,
            preset="phase_a7",
            local_files_only=local_files_only,
        )

    # ─────────────────────────── public API ──────────────────────────────────

    def predict(
        self,
        image_path: "Path | str | None",
        caption: str | None,
        sample_id: str | None = None,
    ) -> VerificationResult:
        """Run verification on a single (image, caption) pair.

        Returns a VerificationResult with verdict, calibrated scores, and
        a deterministic explanation.  Missing modalities return UNCERTAIN.
        """
        t0 = time.perf_counter()
        result = VerificationResult(verdict="UNCERTAIN", sample_id=sample_id)

        # ── Guard: missing inputs ────────────────────────────────────────────
        if image_path is None and (caption is None or caption.strip() == ""):
            result.uncertainty_reasons.append("Both image and caption are missing.")
            result.explanation = self._explain(result)
            result.processing_time_ms = (time.perf_counter() - t0) * 1000
            return result

        if image_path is None:
            result.uncertainty_reasons.append("Image is missing; text-only analysis not supported.")
            result.explanation = self._explain(result)
            result.processing_time_ms = (time.perf_counter() - t0) * 1000
            return result

        img_path = Path(image_path)
        if not img_path.exists():
            result.uncertainty_reasons.append(f"Image file not found: {img_path.name}")
            result.explanation = self._explain(result)
            result.processing_time_ms = (time.perf_counter() - t0) * 1000
            return result

        effective_caption = (caption or "").strip() or "No caption provided."

        # ── Run frozen pipeline ───────────────────────────────────────────────
        try:
            out = self._pipe.predict(img_path, effective_caption, sample_id=sample_id)
        except Exception as exc:
            result.uncertainty_reasons.append(f"Inference error: {type(exc).__name__}: {exc}")
            result.explanation = self._explain(result)
            result.processing_time_ms = (time.perf_counter() - t0) * 1000
            return result

        # ── Record model availability ─────────────────────────────────────────
        result.model_availability = {
            "hammer": "available" if out.manipulation_prob_raw is not None else "unavailable",
            "a6_syn": "available" if out.synthetic_image_prob_raw is not None else "unavailable",
            "c0_cosine": "available" if out.image_text_mismatch_prob_raw is not None else "unavailable",
        }

        # ── Calibrate HAMMER manipulation probability ─────────────────────────
        if out.manipulation_prob_raw is not None:
            T = self._params.get("hammer_temperature", 1.0)
            cal_manip = _temperature_apply(out.manipulation_prob_raw, T)
            result.manipulation_score_raw = round(float(out.manipulation_prob_raw), 5)
            result.manipulation_score_calibrated = round(cal_manip, 5)
        else:
            result.uncertainty_reasons.append("HAMMER manipulation score unavailable.")

        # ── Calibrate synthetic-image probability ─────────────────────────────
        if out.synthetic_image_prob_raw is not None:
            coef = self._params.get("syn_platt_coef", 1.0)
            intercept = self._params.get("syn_platt_intercept", 0.0)
            cal_syn = _platt_apply(float(out.synthetic_image_prob_raw), coef, intercept)
            result.synthetic_score_raw = round(float(out.synthetic_image_prob_raw), 5)
            result.synthetic_score_calibrated = round(cal_syn, 5)

        # ── Calibrate consistency probability ─────────────────────────────────
        if out.image_text_mismatch_prob_raw is not None:
            coef = self._params.get("cons_platt_coef", 1.0)
            intercept = self._params.get("cons_platt_intercept", 0.0)
            cal_cons = _platt_apply(float(out.image_text_mismatch_prob_raw), coef, intercept)
            result.consistency_score_raw = round(float(out.image_text_mismatch_prob_raw), 5)
            result.consistency_score_calibrated = round(cal_cons, 5)

        # ── Manipulation type classification ──────────────────────────────────
        if out.manipulation_type_probs is not None:
            result.manipulation_types = {
                k: round(float(v), 5) for k, v in out.manipulation_type_probs.items()
            }

        # ── Localization evidence (raw preserved; user-facing gated by applicability) ──
        if out.predicted_bbox_xyxy is not None:
            bbox = out.predicted_bbox_xyxy
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area > 0:
                result.raw_bbox_evidence = [round(float(c), 1) for c in bbox]
                if (
                    result.manipulation_score_calibrated is not None
                    and result.manipulation_score_calibrated >= self._params.get("hammer_manip_abstain_low", 0.30)
                ):
                    result.bbox_evidence = result.raw_bbox_evidence

        # Only surface high-confidence manipulated tokens
        if out.predicted_manipulated_tokens is not None:
            high_conf = [t for t in out.predicted_manipulated_tokens if t.get("prob", 0.0) >= 0.9]
            if high_conf:
                result.token_evidence = [
                    {
                        "token": t.get("word") or t.get("token", ""),
                        "word_index": t.get("word_index"),
                        "prob": round(float(t["prob"]), 4),
                    }
                    for t in high_conf[:20]
                ]

        # ── Caption & Applicability checks (policy v1.2) ──────────────────────
        cap_info = self._classify_caption(effective_caption)
        syn_high = self._params.get("syn_abstain_high", 0.75)
        manip_thr = self._params.get("hammer_manip_threshold", 0.50)
        strong_syn = (
            result.synthetic_score_calibrated is not None
            and result.synthetic_score_calibrated >= syn_high
        )

        # Consistency is not applicable to origin-only AI disclosures (meta-text, not scene content)
        if cap_info["is_origin_only_caption"]:
            result.consistency_applicable = False

        # HAMMER localization is human-news-manipulation scoped; on strongly synthetic images
        # where HAMMER does not reach the FAKE threshold, suppress user-facing bbox/tokens
        # (raw outputs remain in raw_bbox_evidence / manipulation_types for Technical Details).
        if strong_syn and (
            result.manipulation_score_calibrated is None
            or result.manipulation_score_calibrated < manip_thr
        ):
            result.localization_applicable = False
            result.bbox_evidence = None
            result.token_evidence = None

        # ── Verdict logic (policy v1.2) ───────────────────────────────────────
        result.verdict, result.uncertainty_reasons = self._decide_verdict(
            result, caption=effective_caption
        )

        # ── Explanation ───────────────────────────────────────────────────────
        result.explanation = self._explain(result, caption=effective_caption)
        result.processing_time_ms = round((time.perf_counter() - t0) * 1000, 1)
        return result

    # ─────────────────────────── verdict logic ───────────────────────────────

    _AI_DISCLOSURE_MARKERS = (
        "ai-generated",
        "ai generated",
        "ai-created",
        "ai artwork",
        "ai art",
        "generated by ai",
        "generated with ai",
        "generated by a diffusion",
        "synthetic image",
        "synthetic scene",
        "diffusion model",
        "midjourney",
        "stable diffusion",
        "dall-e",
        "dalle",
    )

    _AUTHENTICITY_CLAIM_MARKERS = (
        "eyewitness",
        "authentic photo",
        "authentic photograph",
        "real photo",
        "real photograph",
        "genuine photo",
        "genuine photograph",
        "unfiltered photo",
        "captured at the scene",
        "breaking news",
    )

    _ORIGIN_META_STOPWORDS = {
        "a", "an", "the", "this", "that", "is", "was", "are", "of", "by", "with",
        "for", "from", "in", "on", "to", "and", "or", "digital", "synthetic",
        "image", "artwork", "art", "illustration", "picture", "photo", "photograph",
        "scene", "visual", "demonstration", "created", "generated", "made", "using",
        "model", "diffusion", "ai", "artificial", "intelligence", "midjourney",
        "stable", "dalle", "dall", "e", "neutral", "disclosure", "caption",
    }

    @classmethod
    def _has_ai_disclosure(cls, caption: str) -> bool:
        """Return True when caption explicitly discloses AI/synthetic generation."""
        text = caption.lower()
        return any(m in text for m in cls._AI_DISCLOSURE_MARKERS)

    @classmethod
    def _has_authenticity_claim(cls, caption: str) -> bool:
        """Return True when caption explicitly claims photographic/eyewitness authenticity."""
        text = caption.lower()
        return any(m in text for m in cls._AUTHENTICITY_CLAIM_MARKERS)

    @classmethod
    def _is_origin_only_caption(cls, caption: str) -> bool:
        """Return True if caption states AI/synthetic origin without describing scene content."""
        if not cls._has_ai_disclosure(caption):
            return False
        words = [
            w.strip(".,!?;:\"'()-")
            for w in caption.lower().split()
        ]
        content_words = [w for w in words if w and w not in cls._ORIGIN_META_STOPWORDS]
        return len(content_words) <= 1

    @classmethod
    def _classify_caption(cls, caption: str) -> dict[str, bool]:
        has_disclosure = cls._has_ai_disclosure(caption)
        has_auth_claim = cls._has_authenticity_claim(caption)
        is_origin_only = cls._is_origin_only_caption(caption) and not has_auth_claim
        return {
            "has_ai_disclosure": has_disclosure,
            "has_authenticity_claim": has_auth_claim,
            "is_origin_only_caption": is_origin_only,
            "contradictory_disclosure": has_disclosure and has_auth_claim,
        }

    def _decide_verdict(
        self, r: VerificationResult, caption: str = ""
    ) -> tuple[Verdict, list[str]]:
        """Apply calibrated thresholds (policy v1.2) to produce a three-way verdict."""
        reasons: list[str] = []
        p = r.manipulation_score_calibrated
        p_syn = r.synthetic_score_calibrated
        p_cons = r.consistency_score_calibrated

        manip_thr = self._params.get("hammer_manip_threshold", 0.50)
        abs_low   = self._params.get("hammer_manip_abstain_low", 0.30)
        syn_high  = self._params.get("syn_abstain_high", 0.75)
        cons_thr  = self._params.get("cons_mismatch_threshold", 0.55)

        cap_info = self._classify_caption(caption)
        has_disclosure = cap_info["has_ai_disclosure"]
        contradictory_disclosure = cap_info["contradictory_disclosure"]
        consistency_applicable = r.consistency_applicable and not cap_info["is_origin_only_caption"]

        strong_syn = p_syn is not None and p_syn >= syn_high
        strong_mismatch = (
            consistency_applicable and p_cons is not None and p_cons >= cons_thr
        )

        # ── HAMMER not available ─────────────────────────────────────────────
        if p is None:
            reasons.append("Primary manipulation detector (HAMMER) unavailable.")
            return "UNCERTAIN", reasons

        # ── Contradictory disclosure (claims both AI origin & real photo) ─────
        if contradictory_disclosure:
            reasons.append(
                "Caption contains contradictory claims (both AI-generation disclosure and photographic authenticity)."
            )
            return "UNCERTAIN", reasons

        # ── Borderline JPEG / compression artifact guard ─────────────────────
        if (
            manip_thr <= p < 0.82
            and (p_syn is None or p_syn < 0.15)
            and (not consistency_applicable or p_cons is None or p_cons < 0.5)
        ):
            reasons.append(
                "Borderline manipulation signal without synthetic or contextual corroboration; "
                "abstaining to avoid compression-artifact false positives."
            )
            return "UNCERTAIN", reasons

        # ── Low HAMMER manipulation score: check for contradictory signals ───
        if p < abs_low:
            if strong_syn and not has_disclosure:
                reasons.append(
                    "Strong AI-generated image signal detected without explicit AI disclosure in the caption."
                )
                if strong_mismatch:
                    reasons.append(
                        "Image-text mismatch detected, contradicting an authentic news-photograph presentation."
                    )
                return "UNCERTAIN", reasons

            if strong_mismatch:
                reasons.append(
                    "Strong image-text contextual mismatch detected despite low localized manipulation; "
                    "the image may be used out of context."
                )
                if strong_syn and has_disclosure:
                    reasons.append(
                        "The image appears AI-generated and is disclosed as such, but its caption does not align with the visual content."
                    )
                return "UNCERTAIN", reasons

            if strong_syn and has_disclosure:
                reasons.append(
                    "Image appears AI-generated and is explicitly disclosed as synthetic in the caption; "
                    "synthetic origin alone does not indicate deception."
                )
                return "REAL", reasons

            return "REAL", reasons

        # ── Abstention band [0.30, 0.74) ──────────────────────────────────────
        if abs_low <= p < manip_thr:
            if strong_syn and has_disclosure and cap_info["is_origin_only_caption"]:
                reasons.append(
                    "The image appears AI-generated and is disclosed as synthetic, while localized manipulation "
                    "checks are inconclusive on fully synthetic imagery."
                )
                return "UNCERTAIN", reasons
            if strong_syn and not has_disclosure:
                reasons.append(
                    "Strong AI-generated image signal detected without explicit AI disclosure in the caption."
                )
            reasons.append(
                "Manipulation signal falls in an inconclusive confidence range; "
                "cannot reliably confirm authenticity or tampering."
            )
            return "UNCERTAIN", reasons

        # ── Potential FAKE — require at least one corroborating signal ────────
        if p >= manip_thr:
            corroborating = []

            if r.localization_applicable and r.manipulation_types:
                top_type = max(r.manipulation_types, key=r.manipulation_types.get)
                top_prob = r.manipulation_types[top_type]
                if top_prob >= 0.6:
                    corroborating.append(f"manipulation type '{top_type}'")

            if r.bbox_evidence is not None:
                corroborating.append("localised image region flagged")

            if r.token_evidence is not None:
                corroborating.append("altered caption words flagged")

            if strong_mismatch:
                corroborating.append("image-text contextual mismatch")

            if corroborating:
                return "FAKE", reasons

            reasons.append(
                "Elevated manipulation score without corroborating localization or mismatch evidence; "
                "abstaining to avoid a false positive."
            )
            return "UNCERTAIN", reasons

        reasons.append("Evidence insufficient for a definitive verdict.")
        return "UNCERTAIN", reasons

    # ─────────────────────────── explanation templates ────────────────────────

    def _explain(self, r: VerificationResult, caption: str = "") -> str:
        """Produce a concise, plain-English explanation consistent with the verdict."""
        cap_info = self._classify_caption(caption)
        has_disclosure = cap_info["has_ai_disclosure"]
        syn_high = self._params.get("syn_abstain_high", 0.75)
        cons_thr = self._params.get("cons_mismatch_threshold", 0.55)
        strong_syn = r.synthetic_score_calibrated is not None and r.synthetic_score_calibrated >= syn_high
        strong_mismatch = (
            r.consistency_applicable
            and not cap_info["is_origin_only_caption"]
            and r.consistency_score_calibrated is not None
            and r.consistency_score_calibrated >= cons_thr
        )

        if r.verdict == "REAL":
            if strong_syn and has_disclosure:
                return (
                    "The image appears to be AI-generated and is explicitly disclosed as synthetic in the caption. "
                    "No deceptive manipulation was detected."
                )
            return (
                "No significant visual manipulation, undisclosed synthetic origin, or image-text mismatch "
                "was detected. The content appears authentic based on available evidence."
            )

        if r.verdict == "FAKE":
            parts = ["This content shows strong evidence of digital manipulation."]
            if r.localization_applicable and r.manipulation_types:
                top_type = max(r.manipulation_types, key=r.manipulation_types.get)
                if r.manipulation_types[top_type] >= 0.6:
                    human_type = (
                        top_type.replace("_", " ")
                        .replace("&", " and ")
                        .replace("swap", "replacement")
                        .replace("attribute", "attribute edit")
                    )
                    parts.append(f"Primary detected edit: {human_type}.")
            if r.bbox_evidence is not None:
                parts.append("A manipulated region has been highlighted on the image.")
            if r.token_evidence:
                parts.append("Potentially altered words have been highlighted in the caption.")
            if strong_mismatch:
                parts.append("The caption also shows a contextual mismatch with the image.")
            return " ".join(parts)

        # UNCERTAIN
        if cap_info["contradictory_disclosure"]:
            return (
                "The system cannot reliably verify this content because the caption contains "
                "contradictory claims about AI generation and photographic authenticity."
            )

        if strong_syn and has_disclosure and cap_info["is_origin_only_caption"]:
            return (
                "The image appears to be AI-generated and is disclosed as synthetic in the caption. "
                "Contextual consistency and localized manipulation checks are inconclusive or not applicable "
                "for origin-only disclosures."
            )

        parts = [
            "The system cannot reliably classify this content as authentic or deceptive."
        ]
        if strong_syn and not has_disclosure:
            parts.append(
                "Strong AI-generated image signals were detected without an explicit AI disclosure in the caption."
            )
        if strong_mismatch:
            parts.append(
                "The caption appears contextually inconsistent with the image."
            )
        if r.uncertainty_reasons and not (strong_syn or strong_mismatch):
            parts.append(r.uncertainty_reasons[0])
        return " ".join(parts)
