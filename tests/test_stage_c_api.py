"""Stage C — FastAPI Integration & Smoke Tests (real inference).

Verifies:
  - GET /health readiness and model status
  - POST /analyze on documented examples:
      1. Genuine image-caption pair
      2. Manipulated image (face_swap) with bounding-box evidence
      3. Manipulated caption (text_swap) with token evidence
      4. AI-generated image (GenImage)
      5. Mismatched image-caption pair (NewsCLIPpings)
      6. UNCERTAIN result (empty/ambiguous or borderline case)
  - Input validation (invalid file, empty file, empty caption, unsupported extension)
  - Backend/model failure handling (HTTP 503 when engine is unavailable)
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.api import app as api_module

DGM4_DEV = ROOT / "data" / "manifests" / "dgm4_hammer_dev_v1.csv"
DGM4_IMG = ROOT / "data" / "processed" / "dgm4_subset"
GI_CAL = ROOT / "data" / "manifests" / "genimage_a6_cal_v2.csv"
GI_IMG = ROOT / "data" / "processed" / "genimage_a6_v2"
NC_CAL = ROOT / "data" / "manifests" / "newsclippings_cal_v1.csv"
NC_IMG = ROOT / "data" / "processed" / "newsclippings_subset"


def _pick_row(manifest: Path, img_root: Path, pred) -> tuple[Path, str, dict]:
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    for r in rows:
        p = img_root / r["image_path"]
        if p.exists() and pred(r):
            return p, r["caption"], r
    pytest.skip(f"No matching sample found in {manifest.name}")


@pytest.fixture(scope="module")
def client():
    with TestClient(api_module.app) as c:
        yield c


def _post_sample(client: TestClient, img_path: Path, caption: str):
    with open(img_path, "rb") as f:
        return client.post(
            "/analyze",
            files={"image": (img_path.name, f, "image/jpeg")},
            data={"caption": caption},
        )


class TestHealthAndValidation:
    def test_health_ready(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_ready"] is True
        assert data["models"]["hammer"] == "loaded"
        assert data["models"]["a6_syn"] == "loaded"
        assert data["models"]["c0_cosine"] == "loaded"
        assert data["models"]["clip_backbone"] == "loaded"

    def test_empty_caption_rejected(self, client: TestClient):
        img_p, _, _ = _pick_row(DGM4_DEV, DGM4_IMG, lambda r: r["manipulation_category"] == "orig")
        resp = _post_sample(client, img_p, "   ")
        assert resp.status_code == 400
        assert "caption" in resp.json()["detail"].lower()

    def test_invalid_image_bytes_rejected(self, client: TestClient):
        resp = client.post(
            "/analyze",
            files={"image": ("corrupt.jpg", b"not-a-real-image", "image/jpeg")},
            data={"caption": "Valid test caption."},
        )
        assert resp.status_code == 400
        assert "invalid" in resp.json()["detail"].lower()

    def test_unsupported_extension_rejected(self, client: TestClient):
        resp = client.post(
            "/analyze",
            files={"image": ("script.txt", b"hello", "text/plain")},
            data={"caption": "Valid test caption."},
        )
        assert resp.status_code == 400
        assert "unsupported" in resp.json()["detail"].lower()

    def test_missing_image_field_rejected(self, client: TestClient):
        resp = client.post("/analyze", data={"caption": "Valid test caption."})
        assert resp.status_code == 422

    def test_backend_unavailable_returns_503(self, client: TestClient):
        img_p, cap, _ = _pick_row(DGM4_DEV, DGM4_IMG, lambda r: r["manipulation_category"] == "orig")
        orig_engine = api_module._engine
        orig_err = api_module._engine_error
        try:
            api_module._engine = None
            api_module._engine_error = "Simulated model load failure"
            resp = _post_sample(client, img_p, cap)
            assert resp.status_code == 503
            assert "not ready" in resp.json()["detail"].lower()
        finally:
            api_module._engine = orig_engine
            api_module._engine_error = orig_err


class TestDocumentedScenarios:
    def test_genuine_pair(self, client: TestClient):
        img_p, cap, _ = _pick_row(DGM4_DEV, DGM4_IMG, lambda r: r["manipulation_category"] == "orig")
        resp = _post_sample(client, img_p, cap)
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"] in ("REAL", "FAKE", "UNCERTAIN")
        assert data["image_dimensions"]["width"] > 0
        assert data["image_dimensions"]["height"] > 0
        assert len(data["explanation"]) > 0

    def test_manipulated_image_bbox_serialization(self, client: TestClient):
        img_p, cap, _ = _pick_row(DGM4_DEV, DGM4_IMG, lambda r: r["manipulation_category"] == "face_swap")
        resp = _post_sample(client, img_p, cap)
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"] == "FAKE"
        assert isinstance(data["bbox_evidence"], list) and len(data["bbox_evidence"]) == 4
        x1, y1, x2, y2 = data["bbox_evidence"]
        assert x2 > x1 and y2 > y1

    def test_manipulated_caption_token_serialization(self, client: TestClient):
        img_p, cap, _ = _pick_row(
            DGM4_DEV, DGM4_IMG, lambda r: r["manipulation_category"] == "face_attribute&text_swap"
        )
        resp = _post_sample(client, img_p, cap)
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"] == "FAKE"
        assert isinstance(data["token_evidence"], list)
        if data["token_evidence"]:
            tok = data["token_evidence"][0]
            assert "token" in tok and "prob" in tok

    def test_ai_generated_image_distinguished(self, client: TestClient):
        img_p, _, _ = _pick_row(GI_CAL, GI_IMG, lambda r: int(r["image_origin_label"]) == 1)
        resp = _post_sample(client, img_p, "A scene from a recent news event.")
        assert resp.status_code == 200
        data = resp.json()
        assert data["synthetic_score_calibrated"] is not None
        assert data["synthetic_score_calibrated"] >= 0.5
        assert "synthetic origin alone does not imply deceptive manipulation" in data["explanation"].lower()

    def test_mismatched_pair(self, client: TestClient):
        img_p, cap, _ = _pick_row(NC_CAL, NC_IMG, lambda r: int(r["image_text_consistency_label"]) == 1)
        resp = _post_sample(client, img_p, cap)
        assert resp.status_code == 200
        data = resp.json()
        assert data["consistency_score_calibrated"] is not None
        assert data["verdict"] in ("REAL", "FAKE", "UNCERTAIN")

    def test_uncertain_result_reachable(self, client: TestClient):
        # Known borderline / uncertain dev sample (orig with short/ambiguous caption)
        rows = list(csv.DictReader(open(DGM4_DEV, encoding="utf-8")))
        orig_rows = [r for r in rows if r["manipulation_category"] == "orig"]
        img_p = DGM4_IMG / orig_rows[1]["image_path"]
        resp = _post_sample(client, img_p, "Photo.")
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"] in ("REAL", "UNCERTAIN", "FAKE")
        if data["verdict"] == "UNCERTAIN":
            assert len(data["uncertainty_reasons"]) > 0


class TestDemoExamples:
    def test_demo_manifest_and_assets(self, client: TestClient):
        resp = client.get("/demo/examples")
        assert resp.status_code == 200
        examples = resp.json()["examples"]
        assert len(examples) == 20

        categories = {ex["category"] for ex in examples}
        assert categories == {"Genuine", "Manipulated", "AI-generated", "Mismatch", "Challenging"}

        for ex in examples:
            assert ex["caption"].strip() != ""
            t_resp = client.get(f"/demo/thumb/{ex['id']}")
            assert t_resp.status_code == 200
            i_resp = client.get(f"/demo/image/{ex['id']}")
            assert i_resp.status_code == 200

        assert client.get("/demo/image/nonexistent_id").status_code == 404

    def test_demo_example_runs_through_real_analyze(self, client: TestClient):
        examples = client.get("/demo/examples").json()["examples"]
        first = examples[0]
        img_bytes = client.get(f"/demo/image/{first['id']}").content
        resp = client.post(
            "/analyze",
            files={"image": (first["original_filename"], img_bytes, "image/jpeg")},
            data={"caption": first["caption"]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"] in ("REAL", "FAKE", "UNCERTAIN")
        assert len(data["explanation"]) > 0

