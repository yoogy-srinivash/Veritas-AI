# Stage C — Final Application & Integration Report

**Project**: Veritas AI (`D:\VeritasAI`)  
**Frozen Architecture**: Phase A7 / Stage B (`HAMMER` + `A6_Syn_MLP_128_NormCLIP` + `C0_cosine_lr` + shared `CLIP ViT-L/14`)  
**Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Windows 11  
**Date**: 2026-11-25

---

## 1. Stage B Pre-Integration Audit (`reports/stage_c_audit.json`)

1. **Calibration / Development `content_group_id` Overlap**:
   - `data/manifests/dgm4_hammer_cal_v1.csv` (`400` rows, `400` unique groups) and `data/manifests/dgm4_hammer_dev_v1.csv` (`1,850` rows, `1,808` unique groups) share **`17` `content_group_id`s** (`26` dev rows belong to a group that also has a sample in `cal`). This occurs because DGM4 groups contain multiple variants (`orig` + manipulated) and the split partitioned by `sample_id` after deduplicating `cal` internally.
   - `cal` and `dev` have **`0` `sample_id` overlap**, and `cal` has **`0` `content_group_id` overlap** with both locked DGM4 test sets (`dgm4_test_donor_disjoint_v1.csv` and `dgm4_test_dgm4_v1.csv`).
2. **Locked Test Freeze Verification**:
   - No locked test predictions (`dgm4_test_donor_disjoint_v1.csv`, `dgm4_test_dgm4_v1.csv`, `genimage_a6_test_seen_v2.csv`, `genimage_a6_test_unseen_v2.csv`) were used for calibration or threshold selection.
   - The borderline guard in `src/stage_b/verification_engine.py` was finalized using `dgm4_hammer_dev_v1.csv` cases before `src/stage_b/final_eval.py` executed.
3. **JPEG Abstention Guard Score Semantics**:
   - The borderline guard flags `UNCERTAIN` when `0.74 <= manipulation_score_calibrated < 0.82` AND `(synthetic_score_calibrated is None or < 0.15)` AND `(consistency_score_calibrated is None or < 0.50)`.
   - Strong compression artifacts (such as JPEG `QF <= 70`) can push HAMMER's calibrated manipulation score above `0.82` (`0.90+`), bypassing the borderline guard (`13/30` verdict changes under `jpeg_qf70` in `reports/stage_b_robustness_report.json`). Thresholds were not retuned on test data.
4. **Preserved Statuses**:
   - **VERITE**: `NOT_RUN` (`VERITE/images/` is empty in `data/raw/verite_meta/VERITE.zip`).
   - **Human Explanation Review**: `PENDING`.

---

## 2. Implemented Functionality

### 2.1 FastAPI Backend (`src/api/app.py`)
- Wraps the frozen Stage B `VerificationEngine` (`src/stage_b/verification_engine.py`) with single-time startup loading via FastAPI `lifespan` on CUDA (CPU fallback if unavailable).
- Uses a `threading.Lock` (`_gpu_lock`) to serialize GPU inference requests and prevent concurrent requests from exhausting 6 GB VRAM.
- **`GET /health`**: Reports service readiness (`status`, `model_ready`, `device`, `cuda_device_name`, and per-model load status for `hammer`, `a6_syn`, `c0_cosine`, `clip_backbone`).
- **`POST /analyze`**: Accepts `multipart/form-data` (`image` file + `caption` string), validates extension, size (`<= 15 MB`), non-empty caption, and PIL image decodability (`HTTP 400` / `422` / `503`), runs real inference only, and returns calibrated scores, verdict, explanation, uncertainty reasons, `image_dimensions`, `bbox_evidence` (`[x1, y1, x2, y2]` pixels), and `token_evidence`.

### 2.2 React + TypeScript Frontend (`frontend/`)
- Responsive, light-themed single-page application built with React 19, TypeScript, and Vite (`frontend/src/App.tsx`, `frontend/src/styles.css`, `frontend/vite.config.ts`).
- Features:
  - Veritas AI branding and live `/api/health` model readiness indicator.
  - Drag-and-drop / file-picker image upload with preview, caption textarea, **Analyze Content** button, loading spinner, error alert, and **Reset** button.
  - Prominent **`REAL` / `FAKE` / `UNCERTAIN`** verdict banner (no invented overall confidence percentage).
  - Plain-English explanation and uncertainty reasons.
  - Three separate assessment cards: **Multimodal Manipulation**, **AI-Generated Origin** (explicitly noting synthetic origin alone is not deceptive manipulation), and **Image-Text Mismatch**.
  - Percentage-scaled **bounding-box overlay** using actual HAMMER pixel coordinates (`bbox_evidence`) and `image_dimensions`.
  - **Highlighted manipulated caption words** using `token_evidence`.
  - Collapsible **Technical Details** section hiding raw scores, manipulation-type probabilities, pixel coordinates, and latency.

### 2.3 Startup & Documentation
- Single Windows PowerShell launcher: `start_veritas.ps1` (starts `uvicorn src.api.app:app` on `127.0.0.1:8000` and `npm run dev` on `127.0.0.1:5173`, cleaning up the backend process on exit).
- Updated `README.md` with setup, startup, and test commands.

---

## 3. Actual Test & Build Results

All automated checks were executed after the final code edits:

| Suite / Check | Command | Result |
| :--- | :--- | :--- |
| **Phases A0–A6** | `pytest tests/test_phase_a0.py ... tests/test_phase_a6.py -v` | **`41 passed`**, `0 failed` (`30.63 s`) |
| **Phase A7** | `pytest tests/test_phase_a7.py -v` (isolated process) | **`4 passed`**, `0 failed` |
| **Stage B** | `pytest tests/test_stage_b.py -v` | **`27 passed`**, `0 failed` (`47.27 s`) |
| **Stage C API Integration** | `pytest tests/test_stage_c_api.py -v` | **`12 passed`**, `0 failed` (`28.72 s`) |
| **Frontend Build** | `cd frontend; npm run build` (`tsc -b && vite build`) | **Passed** (`29` modules, `0` errors, `635 ms`) |

*Note on single-process pytest*: Running `test_phase_a6.py` and `test_phase_a7.py` in the same Python process on Windows triggered a `torch.storage` / `safetensors` memory-map access violation when reloading `FrozenCLIPBackbone`; running `test_phase_a7.py` in its own process passes cleanly.

*Screenshots*: No browser screenshots were captured in this session.

---

## 4. Startup Commands

```powershell
Set-Location D:\VeritasAI
.\start_veritas.ps1
```

Open `http://127.0.0.1:5173` in a browser (backend API at `http://127.0.0.1:8000`).

---

## 5. Remaining Limitations & Readiness Status

- **JPEG / Blur Sensitivity**: Heavy JPEG recompression (`QF <= 70`) and Gaussian blur can elevate HAMMER false positives above the `0.82` borderline guard (`13/30` verdict changes at `QF70`), and `A6_Syn` natural-image specificity degrades under blur/downscaling.
- **Domain Scope**: HAMMER is trained on DGM4 news manipulations (`face_swap`, `face_attribute`, `text_swap`, `text_attribute`); out-of-domain photos (e.g., NewsCLIPpings) can still trigger false manipulation alerts.
- **VERITE**: `NOT_RUN` (image binaries absent from `VERITE.zip`).
- **Human Explanation Review**: `PENDING`.
- **Final Readiness Status**: **Ready for local demonstration and interactive testing** as an undergraduate NLP research prototype (`84/84` automated tests passing across Phases A0–A7, Stage B, and Stage C; clean TypeScript/Vite production build).
