"""Stage C — Minimal FastAPI Backend for Veritas AI.

Wraps the frozen Stage B VerificationEngine (HAMMER + A6_Syn + C0_cosine +
shared CLIP ViT-L/14) with:
  - Single-time startup loading on CUDA (with CPU fallback if unavailable)
  - Thread-safe GPU inference lock to prevent concurrent requests from exhausting VRAM
  - GET /health
  - POST /analyze (multipart/form-data: image file + caption string)
  - Input validation, descriptive HTTP 400/422/503 errors
  - Real inference only (never returns fabricated predictions or fallback scores)
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.stage_b.verification_engine import VerificationEngine

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEMO_DIR = ROOT / "data" / "demo_examples"
DEMO_MANIFEST_PATH = DEMO_DIR / "manifest.json"

_engine: VerificationEngine | None = None
_engine_error: str | None = None
_gpu_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the frozen VerificationEngine once at startup."""
    global _engine, _engine_error
    try:
        _engine = VerificationEngine(local_files_only=True)
        _engine_error = None
    except Exception as exc:
        _engine = None
        _engine_error = f"{type(exc).__name__}: {exc}"
    yield
    _engine = None


app = FastAPI(
    title="Veritas AI Verification API",
    version="1.0.0",
    description="Multimodal content verification (HAMMER + A6_Syn + CLIP consistency).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service and model readiness status."""
    ready = _engine is not None and _engine_error is None
    models: dict[str, str] = {}
    if _engine is not None and hasattr(_engine, "_pipe"):
        pipe = _engine._pipe
        models = {
            "hammer": "loaded" if getattr(pipe, "hammer", None) is not None else "unavailable",
            "a6_syn": "loaded" if getattr(pipe, "syn_a6_model", None) is not None else "unavailable",
            "c0_cosine": "loaded" if getattr(pipe, "consistency_c0_lr", None) is not None else "unavailable",
            "clip_backbone": "loaded" if getattr(pipe, "backbone", None) is not None else "unavailable",
        }
    return {
        "status": "ok" if ready else "degraded",
        "model_ready": ready,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "models": models,
        "error": _engine_error,
    }


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    caption: str = Form(...),
) -> dict[str, Any]:
    """Analyze an uploaded image and caption using real frozen-pipeline inference."""
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail=f"Verification engine is not ready: {_engine_error or 'still initializing'}",
        )

    clean_caption = (caption or "").strip()
    if not clean_caption:
        raise HTTPException(status_code=400, detail="Caption must not be empty.")

    filename = image.filename or "upload.png"
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )

    # Validate image decodability and record natural dimensions for frontend bbox scaling
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            pil_img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as pil_img2:
            rgb_img = pil_img2.convert("RGB")
            img_width, img_height = rgb_img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}")

    # Write validated image to temporary file for VerificationEngine
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext or ".png", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        # Serialize GPU inference to prevent concurrent requests from exhausting 6 GB VRAM
        with _gpu_lock:
            result = _engine.predict(
                image_path=tmp_path,
                caption=clean_caption,
                sample_id=filename,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(exc).__name__}: {exc}",
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    if not result.model_availability or result.model_availability.get("hammer") != "available":
        raise HTTPException(
            status_code=503,
            detail="Primary manipulation detector (HAMMER) failed to produce an output.",
        )

    payload = result.to_dict()
    payload["image_dimensions"] = {"width": img_width, "height": img_height}
    payload["caption"] = clean_caption
    return payload


def _load_demo_manifest() -> dict[str, dict[str, Any]]:
    if not DEMO_MANIFEST_PATH.exists():
        return {}
    data = json.loads(DEMO_MANIFEST_PATH.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data.get("examples", []) if "id" in item}


@app.get("/demo/examples")
def list_demo_examples() -> dict[str, Any]:
    """Return the 20 curated demo examples with allowlisted asset URLs."""
    if not DEMO_MANIFEST_PATH.exists():
        return {"examples": []}
    data = json.loads(DEMO_MANIFEST_PATH.read_text(encoding="utf-8"))
    examples = []
    for item in data.get("examples", []):
        examples.append({
            "id": item["id"],
            "title": item["title"],
            "category": item["category"],
            "caption": item["caption"],
            "source_dataset": item["source_dataset"],
            "ground_truth": item["ground_truth"],
            "attribution": item["attribution"],
            "image_url": f"/api/demo/image/{item['id']}",
            "thumbnail_url": f"/api/demo/thumb/{item['id']}",
            "original_filename": item["original_filename"],
        })
    return {"examples": examples}


@app.get("/demo/image/{example_id}")
def get_demo_image(example_id: str) -> FileResponse:
    """Serve an unmodified original demo image strictly allowlisted by example ID."""
    manifest = _load_demo_manifest()
    item = manifest.get(example_id)
    if not item:
        raise HTTPException(status_code=404, detail="Demo example not found.")
    file_path = DEMO_DIR / "originals" / item["original_filename"]
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Demo image file missing.")
    return FileResponse(file_path)


@app.get("/demo/thumb/{example_id}")
def get_demo_thumb(example_id: str) -> FileResponse:
    """Serve an optimized thumbnail strictly allowlisted by example ID."""
    manifest = _load_demo_manifest()
    item = manifest.get(example_id)
    if not item:
        raise HTTPException(status_code=404, detail="Demo example not found.")
    file_path = DEMO_DIR / "thumbnails" / item["thumbnail_filename"]
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Demo thumbnail file missing.")
    return FileResponse(file_path, media_type="image/jpeg")
