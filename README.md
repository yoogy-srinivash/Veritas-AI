# Veritas AI — Multimodal Content Verification System

Veritas AI is a reproducible multimodal content verification application built around a frozen **Phase A7 / Stage B** architecture:

- **HAMMER** (`checkpoints/HAMMER_checkpoint_best.pth`): Multimodal manipulation detection, manipulation-type classification, bounding-box localization, and altered-word localization.
- **A6_Syn_MLP_128_NormCLIP** (`checkpoints/a6_syn_mlp_128_norm_clip.pt`): AI-generated image detection on frozen `CLIP ViT-L/14`.
- **C0_cosine_lr** (`checkpoints/nc_c0_cosine_lr.joblib`): Contextual image-text consistency on frozen `CLIP ViT-L/14`.
- **Stage B Verification Engine** (`src/stage_b/verification_engine.py`): Calibrated `REAL` / `FAKE` / `UNCERTAIN` verdicts, abstention guards, and deterministic plain-English explanations.

## Requirements & Setup (Windows 11 / RTX 4050)

- Python 3.12 virtual environment at `D:\VeritasAI\.venv` (`pip install -r requirements.txt`)
- Node.js (`v24+`) and `npm`
- Local offline Hugging Face / PyTorch caches under `D:\VeritasAI\data\cache\`

Install frontend dependencies (first time only):

```powershell
Set-Location D:\VeritasAI\frontend
npm install
```

## Running the Application

Launch both the FastAPI backend (`http://127.0.0.1:8000`) and the React frontend (`http://127.0.0.1:5173`) with the single startup script:

```powershell
Set-Location D:\VeritasAI
.\start_veritas.ps1
```

Then open `http://127.0.0.1:5173` in your browser.

## Running Automated Tests

```powershell
Set-Location D:\VeritasAI
D:\VeritasAI\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Documentation & Reports

- [Architecture Specification](docs/ARCHITECTURE.md)
- [Progress Log](docs/PROGRESS.md)
- [Stage B Final Verification Report](STAGE_B_FINAL_VERIFICATION_REPORT.md)
- [Stage C Final Report](STAGE_C_FINAL_REPORT.md)
