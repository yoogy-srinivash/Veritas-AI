"""Stage B regression tests.

Verifies:
  1. Calibration params present and valid
  2. DGM4 cal manifest is group-disjoint from test
  3. Frozen config checksums match actual files
  4. VerificationEngine smoke test (real image + caption)
  5. Graceful handling of missing inputs
  6. InferenceContract round-trip
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

CAL_PARAMS_PATH    = ROOT / "checkpoints" / "stage_b_calibration.json"
FROZEN_CONFIG_PATH = ROOT / "checkpoints" / "stage_b_frozen_config.json"
DGM4_CAL_CSV       = ROOT / "data" / "manifests" / "dgm4_hammer_cal_v1.csv"
DGM4_TEST_CSV      = ROOT / "data" / "manifests" / "dgm4_test_donor_disjoint_v1.csv"
DGM4_VAL_CSV       = ROOT / "data" / "manifests" / "dgm4_val_dgm4_v1.csv"
DGM4_IMG_ROOT      = ROOT / "data" / "processed" / "dgm4_subset"


# ── 1. Calibration params ──────────────────────────────────────────────────

class TestCalibrationParams:
    REQUIRED_KEYS = [
        "hammer_temperature",
        "hammer_manip_threshold",
        "hammer_manip_abstain_low",
        "hammer_manip_abstain_high",
        "syn_platt_coef",
        "syn_platt_intercept",
        "syn_abstain_low",
        "syn_abstain_high",
        "cons_platt_coef",
        "cons_platt_intercept",
        "cons_mismatch_threshold",
    ]

    def test_file_exists(self):
        assert CAL_PARAMS_PATH.exists(), f"Missing: {CAL_PARAMS_PATH}"

    def test_required_keys_present(self):
        params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
        missing = [k for k in self.REQUIRED_KEYS if k not in params]
        assert not missing, f"Missing calibration keys: {missing}"

    def test_temperature_reasonable(self):
        params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
        T = params["hammer_temperature"]
        assert 0.1 <= T <= 20.0, f"Temperature {T} out of reasonable range [0.1, 20]"

    def test_threshold_in_range(self):
        params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
        thr = params["hammer_manip_threshold"]
        assert 0.0 < thr < 1.0, f"Threshold {thr} out of (0, 1)"

    def test_abstain_band_valid(self):
        params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
        low  = params["hammer_manip_abstain_low"]
        high = params["hammer_manip_abstain_high"]
        thr  = params["hammer_manip_threshold"]
        assert low < high, f"abstain_low ({low}) must be < abstain_high ({high})"
        assert high <= thr, f"abstain_high ({high}) should be <= threshold ({thr})"


# ── 2. Cal manifest disjoint from test ────────────────────────────────────

class TestCalManifestDisjoint:
    def test_cal_manifest_exists(self):
        assert DGM4_CAL_CSV.exists(), f"Missing: {DGM4_CAL_CSV}"

    def test_test_manifest_exists(self):
        assert DGM4_TEST_CSV.exists(), f"Missing: {DGM4_TEST_CSV}"

    def test_zero_group_overlap_with_test(self):
        import csv
        cal_groups = {r["content_group_id"]
                      for r in csv.DictReader(open(DGM4_CAL_CSV, encoding="utf-8"))}
        test_groups = {r["content_group_id"]
                       for r in csv.DictReader(open(DGM4_TEST_CSV, encoding="utf-8"))}
        overlap = cal_groups & test_groups
        assert len(overlap) == 0, f"Cal-test group overlap ({len(overlap)} groups): {list(overlap)[:5]}"

    def test_cal_size_reasonable(self):
        import csv
        rows = list(csv.DictReader(open(DGM4_CAL_CSV, encoding="utf-8")))
        assert 300 <= len(rows) <= 500, f"Cal size {len(rows)} outside expected [300, 500]"

    def test_cal_has_both_classes(self):
        import csv
        rows = list(csv.DictReader(open(DGM4_CAL_CSV, encoding="utf-8")))
        labels = {int(r["overall_manipulation_label"]) for r in rows}
        assert 0 in labels and 1 in labels, "Cal set must have both pristine and manipulated samples"


# ── 3. Frozen config checksums ─────────────────────────────────────────────

class TestFrozenConfig:
    CHECKPOINT_KEYS = ["HAMMER", "A6_Syn_MLP_128_NormCLIP", "C0_cosine_lr"]

    def test_frozen_config_exists(self):
        assert FROZEN_CONFIG_PATH.exists(), f"Missing: {FROZEN_CONFIG_PATH}"

    def test_frozen_config_has_required_sections(self):
        cfg = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
        for section in ["checkpoints", "calibration_parameters", "decision_thresholds", "abstention_rules"]:
            assert section in cfg, f"Missing section '{section}' in frozen config"

    def test_hammer_sha256_matches(self):
        cfg = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
        expected = cfg["checkpoints"]["HAMMER"]["sha256"]
        ckpt_path = ROOT / cfg["checkpoints"]["HAMMER"]["path"]
        assert ckpt_path.exists(), f"HAMMER checkpoint not found: {ckpt_path}"
        actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        assert actual == expected, f"HAMMER SHA256 mismatch: got {actual}, expected {expected}"

    def test_a6_syn_sha256_matches(self):
        cfg = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
        entry = cfg["checkpoints"]["A6_Syn_MLP_128_NormCLIP"]
        ckpt_path = ROOT / entry["path"]
        actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        assert actual == entry["sha256"], f"A6_Syn SHA256 mismatch"

    def test_c0_cosine_sha256_matches(self):
        cfg = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
        entry = cfg["checkpoints"]["C0_cosine_lr"]
        ckpt_path = ROOT / entry["path"]
        actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        assert actual == entry["sha256"], f"C0_cosine SHA256 mismatch"

    def test_calibration_sha256_matches(self):
        cfg = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
        entry = cfg["checkpoints"]["stage_b_calibration"]
        ckpt_path = ROOT / entry["path"]
        actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        assert actual == entry["sha256"], f"Calibration SHA256 mismatch"


# ── 4. VerificationEngine smoke test ───────────────────────────────────────

@pytest.fixture(scope="module")
def engine():
    from src.stage_b.verification_engine import VerificationEngine
    return VerificationEngine()


@pytest.fixture(scope="module")
def sample_image_and_caption():
    """Pick the first valid pristine image from DGM4 val."""
    import csv
    rows = list(csv.DictReader(open(DGM4_VAL_CSV, encoding="utf-8")))
    for r in rows:
        p = DGM4_IMG_ROOT / r["image_path"]
        if p.exists() and r["manipulation_category"] == "orig":
            return p, r["caption"], int(r["overall_manipulation_label"])
    pytest.skip("No valid pristine DGM4 val image found.")


class TestVerificationEngineSmoke:
    def test_all_fields_present(self, engine, sample_image_and_caption):
        img_p, caption, _ = sample_image_and_caption
        result = engine.predict(img_p, caption, sample_id="smoke_test")
        assert result.verdict in ("REAL", "FAKE", "UNCERTAIN"), \
            f"Unexpected verdict: {result.verdict}"
        assert isinstance(result.explanation, str) and len(result.explanation) > 0
        assert isinstance(result.uncertainty_reasons, list)
        assert isinstance(result.processing_time_ms, float) and result.processing_time_ms > 0
        assert isinstance(result.model_availability, dict)
        # At minimum, HAMMER should be available
        assert "hammer" in result.model_availability

    def test_manipulation_score_in_range(self, engine, sample_image_and_caption):
        img_p, caption, _ = sample_image_and_caption
        result = engine.predict(img_p, caption, sample_id="smoke_range")
        if result.manipulation_score_calibrated is not None:
            assert 0.0 <= result.manipulation_score_calibrated <= 1.0

    def test_stage_b_fields_populated(self, engine, sample_image_and_caption):
        img_p, caption, _ = sample_image_and_caption
        result = engine.predict(img_p, caption, sample_id="smoke_fields")
        # At least one calibrated score should be populated
        has_score = any([
            result.manipulation_score_calibrated is not None,
            result.synthetic_score_calibrated is not None,
            result.consistency_score_calibrated is not None,
        ])
        assert has_score, "No calibrated scores were populated."


# ── 5. Missing input handling ───────────────────────────────────────────────

class TestVerificationEngineMissingInputs:
    def test_none_image_returns_uncertain(self, engine):
        result = engine.predict(image_path=None, caption="Some caption.")
        assert result.verdict == "UNCERTAIN"
        assert len(result.uncertainty_reasons) > 0

    def test_none_both_returns_uncertain(self, engine):
        result = engine.predict(image_path=None, caption=None)
        assert result.verdict == "UNCERTAIN"

    def test_nonexistent_image_returns_uncertain(self, engine):
        result = engine.predict(
            image_path=ROOT / "data" / "nonexistent_xyz_image.jpg",
            caption="Some caption.",
        )
        assert result.verdict == "UNCERTAIN"
        assert any("not found" in r.lower() for r in result.uncertainty_reasons)

    def test_empty_caption_handled(self, engine, sample_image_and_caption):
        img_p, _, _ = sample_image_and_caption
        result = engine.predict(img_p, caption="")
        # Should not raise; verdict can be anything
        assert result.verdict in ("REAL", "FAKE", "UNCERTAIN")


# ── 6. InferenceContract round-trip ────────────────────────────────────────

class TestInferenceContract:
    def test_verify_function_exists(self):
        from src.stage_b.inference_contract import verify, VerificationRequest, VerificationResponse
        assert callable(verify)

    def test_verify_returns_response(self, sample_image_and_caption):
        from src.stage_b.inference_contract import verify, VerificationRequest
        img_p, caption, _ = sample_image_and_caption
        req = VerificationRequest(image_path=str(img_p), caption=caption, sample_id="contract_test")
        resp = verify(req)
        assert resp.verdict in ("REAL", "FAKE", "UNCERTAIN")
        assert isinstance(resp.explanation, str)
        assert isinstance(resp.processing_time_ms, float)

    def test_verify_to_dict_serializable(self, sample_image_and_caption):
        from src.stage_b.inference_contract import verify, VerificationRequest
        import json
        img_p, caption, _ = sample_image_and_caption
        req = VerificationRequest(image_path=str(img_p), caption=caption)
        resp = verify(req)
        d = resp.to_dict()
        # Should be JSON-serializable
        json_str = json.dumps(d)
        assert len(json_str) > 0

    def test_missing_image_contract(self):
        from src.stage_b.inference_contract import verify, VerificationRequest
        req = VerificationRequest(image_path=None, caption=None)
        resp = verify(req)
        assert resp.verdict == "UNCERTAIN"


# ── 7. Policy v1.1 Verdict & Explanation Consistency ──────────────────────

class TestVerdictPolicyV11:
    """Unit tests for policy v1.1 decision hierarchy without GPU."""

    @pytest.fixture
    def bare_engine(self):
        from src.stage_b.verification_engine import VerificationEngine
        eng = object.__new__(VerificationEngine)
        eng._params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
        return eng

    def _run_decision(self, eng, manip, syn, cons, caption, manip_types=None, bbox=None):
        from src.stage_b.verification_engine import VerificationResult
        r = VerificationResult(
            verdict="UNCERTAIN",
            manipulation_score_calibrated=manip,
            manipulation_score_raw=manip,
            manipulation_types=manip_types,
            synthetic_score_calibrated=syn,
            synthetic_score_raw=syn,
            consistency_score_calibrated=cons,
            consistency_score_raw=cons,
            bbox_evidence=bbox,
        )
        r.verdict, r.uncertainty_reasons = eng._decide_verdict(r, caption=caption)
        r.explanation = eng._explain(r, caption=caption)
        return r

    def test_genuine_matched_content(self, bare_engine):
        r = self._run_decision(bare_engine, 0.08, 0.01, 0.05, "A press conference in London.")
        assert r.verdict == "REAL"
        assert "authentic" in r.explanation.lower()

    def test_strong_localized_manipulation(self, bare_engine):
        r = self._run_decision(
            bare_engine, 0.93, 0.01, 0.25, "Mayor speaks at rally.",
            manip_types={"face_swap": 0.95}, bbox=[10.0, 20.0, 100.0, 120.0],
        )
        assert r.verdict == "FAKE"
        assert "manipulation" in r.explanation.lower()
        assert "raw:" not in r.explanation.lower()

    def test_synthetic_with_honest_disclosure(self, bare_engine):
        r = self._run_decision(
            bare_engine, 0.16, 0.97, 0.20,
            "An AI-generated digital illustration created for visual demonstration.",
        )
        assert r.verdict == "REAL"
        assert "disclosed" in r.explanation.lower()

    def test_synthetic_presented_as_authentic_photo(self, bare_engine):
        # Exact observed bug values: manip=0.183, syn=0.966, cons=0.991
        r = self._run_decision(
            bare_engine, 0.183, 0.966, 0.991,
            "Breaking news: eyewitness photograph captured at the scene earlier today.",
        )
        assert r.verdict == "UNCERTAIN"
        assert "authentic" not in r.explanation.lower() or "cannot reliably" in r.explanation.lower()
        assert "ai-generated" in r.explanation.lower()

    def test_strong_image_text_mismatch(self, bare_engine):
        r = self._run_decision(
            bare_engine, 0.10, 0.01, 0.90,
            "People attend a prayer vigil in Charleston.",
        )
        assert r.verdict == "UNCERTAIN"
        assert "mismatch" in r.explanation.lower() or "inconsistent" in r.explanation.lower()

    def test_low_manip_high_syn_and_mismatch(self, bare_engine):
        r = self._run_decision(
            bare_engine, 0.12, 0.92, 0.88,
            "Official photograph from yesterday's summit.",
        )
        assert r.verdict == "UNCERTAIN"
        assert len(r.uncertainty_reasons) >= 2

    def test_contradictory_disclosed_ai_with_mismatch(self, bare_engine):
        r = self._run_decision(
            bare_engine, 0.16, 0.97, 0.99,
            "An AI-generated digital illustration of a city skyline.",
        )
        assert r.verdict == "UNCERTAIN"
        assert "inconsistent" in r.explanation.lower()

    def test_origin_only_disclosure_suppresses_mismatch_and_out_of_scope(self, bare_engine):
        from src.stage_b.verification_engine import VerificationResult
        cap = "A digital synthetic image generated by a diffusion model."
        cap_info = bare_engine._classify_caption(cap)
        assert cap_info["is_origin_only_caption"] is True

        r = VerificationResult(
            verdict="UNCERTAIN",
            manipulation_score_calibrated=0.710,
            manipulation_score_raw=0.999,
            manipulation_types={"face_swap": 0.996},
            synthetic_score_calibrated=0.966,
            synthetic_score_raw=0.99,
            consistency_score_calibrated=0.985,
            consistency_score_raw=0.99,
            consistency_applicable=False,
            localization_applicable=False,
            bbox_evidence=None,
            raw_bbox_evidence=[10.0, 20.0, 100.0, 120.0],
        )
        r.verdict, r.uncertainty_reasons = bare_engine._decide_verdict(r, caption=cap)
        r.explanation = bare_engine._explain(r, caption=cap)
        assert r.verdict == "UNCERTAIN"
        assert r.bbox_evidence is None
        assert r.raw_bbox_evidence == [10.0, 20.0, 100.0, 120.0]
        assert "not applicable" in r.explanation.lower()

    def test_contradictory_disclosure_claims_ai_and_eyewitness(self, bare_engine):
        cap = "Breaking news: AI-generated eyewitness photograph captured at the scene."
        r = self._run_decision(bare_engine, 0.15, 0.95, 0.50, cap)
        assert r.verdict == "UNCERTAIN"
        assert "contradictory" in r.explanation.lower()

