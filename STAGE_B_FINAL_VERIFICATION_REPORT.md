# Stage B — Final Calibration, Unified Verification & Evaluation Report

**Project**: VeritasAI (`D:\VeritasAI`)  
**Frozen Architecture**: Phase A7 (`StageAVerificationPipeline(preset="phase_a7")`)  
**Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), local CUDA execution  
**Report Date**: 2026-11-25

---

## 1. Frozen Active Architecture & Checkpoints

Only the active `phase_a7` inference components are loaded at runtime (`checkpoints/stage_b_frozen_config.json`):

| Component | Role | Artifact / Checkpoint | SHA-256 (prefix) |
| :--- | :--- | :--- | :--- |
| **HAMMER** (Third-Party) | Primary multimodal manipulation + localization | `checkpoints/HAMMER_checkpoint_best.pth` | `edb26f1ea2787119...` |
| **A6_Syn_MLP_128_NormCLIP** | AI-generated image detection | `checkpoints/a6_syn_mlp_128_norm_clip.pt` | `25fb42407c35db86...` |
| **C0_cosine_lr** | Contextual image-text consistency | `checkpoints/nc_c0_cosine_lr.joblib` | `5e88ef4753999d44...` |
| **CLIP ViT-L/14** | Shared frozen backbone for `A6_Syn` & `C0_cosine` | `openai/clip-vit-large-patch14` | — |
| **Stage B Calibration** | Temperature & Platt scaling parameters | `checkpoints/stage_b_calibration.json` | `a074d5efcb0aa232...` |

All archival Phase A0–A6 models and checkpoints remain preserved untouched in `checkpoints/` and are not loaded during inference.

---

## 2. Leakage-Safe Calibration & Threshold Selection

`dgm4_cal_clean_v1.csv` (`497` rows) overlaps `497/497` with HAMMER's official `metadata/train.json` and was excluded from HAMMER calibration. Instead:

- **HAMMER Calibration Split (`dgm4_hammer_cal_v1.csv`)**: `400` group-disjoint samples carved deterministically (`seed=42`) from `dgm4_val_dgm4_v1.csv` (`0` overlap with HAMMER `train.json` or DGM4 test splits), leaving `1,850` samples in `dgm4_hammer_dev_v1.csv`.
  - *Note*: `dgm4_val_dgm4_v1.csv` originates from DGM4 `metadata/val.json`, which the original HAMMER authors may have used for checkpoint selection; it is treated strictly as development data.
- **Calibration Results (`reports/stage_b_calibration_report.json`)**:

| Detector | Split (`n`) | Method & Parameters | ECE (Before → After) | Brier (Before → After) | NLL (Before → After) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **HAMMER (binary)** | `dgm4_hammer_cal_v1` (`400`) | Temperature scaling (`T = 5.2603`) | `0.1379 → 0.0620` | `0.1377 → 0.1057` | `1.0873 → 0.3440` |
| **A6_Syn_MLP_128_NormCLIP** | `genimage_a6_cal_v2` (`360`) | Platt scaling (`a = 9.4839, b = -5.9610`) | `0.0255 → 0.0150` | `0.0249 → 0.0250` | `0.0854 → 0.0967` |
| **C0_cosine_lr** | `newsclippings_cal_v1` (`347`) | Platt scaling (`a = 15.5138, b = -7.5981`) | `0.1865 → 0.0475` | `0.1645 → 0.1239` | `0.5116 → 0.3823` |

- **Decision Threshold**: A balanced-accuracy sweep over `500` samples from `dgm4_hammer_dev_v1.csv` selected `hammer_manip_threshold = 0.74` (dev balanced accuracy `0.8622`).

---

## 3. Unified Verification Engine & Verdict Policy

Implemented in `src/stage_b/verification_engine.py` (`VerificationEngine`) and exposed via `src/stage_b/inference_contract.py` (`VerificationRequest`, `VerificationResponse`, `verify()`):

- **`REAL`**: Calibrated manipulation probability `< 0.30`. Synthetic origin (`A6_Syn`) or contextual mismatch (`C0_cosine`) alone never triggers a `FAKE` verdict; instead, these signals are reported in `explanation` and `uncertainty_reasons`.
- **`FAKE`**: Calibrated manipulation probability `>= 0.74` AND at least one secondary corroborating signal (`manipulation_types` max `>= 0.6`, positive-area `bbox_evidence`, high-confidence `token_evidence >= 0.9`, or `consistency_score >= 0.55`), provided it is not caught by the borderline guard.
- **`UNCERTAIN`**: Missing image/model, probability in `[0.30, 0.74)`, borderline guard (`[0.74, 0.82)` with `syn_prob < 0.15` and `cons_score < 0.5`), or `>= 0.74` with no corroborating secondary signal.
- **Explanations**: Deterministic templates (no LLM) citing calibrated/raw manipulation probabilities, dominant manipulation category, bounding-box pixel coordinates, altered words, and synthetic/consistency caveats.

---

## 4. Final Evaluation on Locked Test Sets (Evaluated Once After Freeze)

Metrics are reported **strictly per dataset and task**. No cross-dataset combined accuracy is computed.

### 4.1 DGM4 Multimodal Manipulation (`reports/stage_b_final_eval_dgm4.json`)

| Benchmark Split | `n_total` | `n_accepted` (`abstain_rate`) | Acc (Accepted) | Bal Acc (Accepted) | Macro F1 (Accepted) | ROC-AUC (Accepted / Full) | PR-AUC (Accepted / Full) | Pristine Recall | Manip Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DGM4 Donor-Disjoint (Primary)** | `2,229` | `1,962` (`11.98%`) | `0.9001` | `0.8691` | `0.8787` | `0.9378` / `0.9256` | `0.9646` / `0.9600` | `0.7903` | `0.9480` |
| **DGM4 Original Test (Secondary)** | `2,246` | `1,977` (`11.98%`) | `0.9009` | `0.8694` | `0.8791` | `0.9378` / `0.9255` | `0.9649` / — | `0.7903` | `0.9486` |

- **Primary Confusion Matrix (Accepted, `n=1,962`)**: `[[471, 125], [71, 1295]]` (`125` false positives, `71` false negatives).
- **Per-Category Accuracy & Abstention (Primary Donor-Disjoint)**:
  - `orig` (`n=747`): Acc `0.7903`, Abstain `20.21%`
  - `face_swap` (`n=452`): Acc `0.9386`, Abstain `9.96%`
  - `face_attribute` (`n=396`): Acc `0.9564`, Abstain `7.32%`
  - `text_swap` (`n=217`): Acc `0.8796`, Abstain `11.98%`
  - `text_attribute` (`n=88`): Acc `0.9259`, Abstain `7.95%`
  - `face_swap&text_swap` (`n=128`): Acc `1.0000`, Abstain `3.91%`
  - `face_swap&text_attribute` (`n=50`): Acc `0.9787`, Abstain `6.00%`
  - `face_attribute&text_swap` (`n=112`): Acc `1.0000`, Abstain `0.89%`
  - `face_attribute&text_attribute` (`n=39`): Acc `1.0000`, Abstain `0.00%`
- **Localization Evaluation (Primary Donor-Disjoint vs. `metadata/test.json`)**:
  - Visual BBox (`n=1,093` with GT box & predicted bbox): **Mean IoU `0.7711`**, **IoU@50 `0.9204`**, **IoU@75 `0.7667`**.
  - Text Token Word-F1 (`n=519` with GT `fake_text_pos`): **Mean Word-F1 `0.6177`**.

### 4.2 NewsCLIPpings Consistency (`reports/stage_b_final_eval_nc.json`)

Evaluates `C0_cosine_lr` on `image_text_consistency_label` (`newsclippings_test_v1.csv`, `n=497`; NewsCLIPpings is not a manipulation benchmark):
- **Accuracy**: `0.7706` | **Balanced Accuracy**: `0.7708` | **Macro F1**: `0.7689` | **ROC-AUC**: `0.8588` | **PR-AUC**: `0.8711`
- **Confusion Matrix**: `[[213, 35], [79, 170]]`

### 4.3 GenImage Synthetic-Image Detection (`reports/stage_b_final_eval_genimage.json`)

Evaluates `A6_Syn_MLP_128_NormCLIP` on `image_origin_label` (`n=366` seen, `n=1,040` unseen):
- **GenImage Seen (`n=366`)**: Accuracy `0.9727`, Balanced Accuracy `0.9725`, Macro F1 `0.9726`, ROC-AUC `0.9929`, PR-AUC `0.9942`, CM `[[172, 6], [4, 184]]`.
- **GenImage Unseen (`n=1,040`)**: Accuracy `0.9365`, Balanced Accuracy `0.9365`, Macro F1 `0.9365`, ROC-AUC `0.9812`, PR-AUC `0.9793`, CM `[[492, 28], [38, 482]]`.

### 4.4 VERITE Generalization Audit (`reports/stage_b_verite_report.json`)

- **Status**: **`NOT_RUN`** (Blocked on missing image binaries).
- **Finding**: `data/raw/verite_meta/VERITE.zip` contains `1,001` metadata rows (`true`: `338`, `miscaptioned`: `338`, `out-of-context`: `325`) in `VERITE/VERITE.csv`, but the `VERITE/images/` directory inside the archive is empty (`0` image files). Semantic differences between VERITE (`miscaptioned` / `out-of-context` real images) and DGM4 (`face_swap` / `text_swap` manipulations) are documented in the report.

---

## 5. Robustness, Modality Ablation & Difficult Cases

- **Robustness Evaluation (`reports/stage_b_robustness_report.json`, `n=30` dev samples)**:
  - `jpeg_qf96`: `3/30` (`10.0%`) verdict changes, mean $\Delta$ `+0.0386` (max `0.3360`)
  - `jpeg_qf70`: `13/30` (`43.3%`) verdict changes, mean $\Delta$ `+0.1372` (max `0.8419`)
  - `jpeg_qf50`: `10/30` (`33.3%`) verdict changes, mean $\Delta$ `+0.1485` (max `0.8377`)
  - `gaussian_s1`: `7/30` (`23.3%`) verdict changes, mean $\Delta$ `+0.0260` (max `0.4168`)
  - `resize_224`: `4/30` (`13.3%`) verdict changes, mean $\Delta$ `-0.0277` (max `0.2778`)
  - Confirms HAMMER's sensitivity to JPEG recompression (`QF <= 70`).
- **HAMMER Modality Ablation (`reports/stage_b_modality_ablation.json`, `n=100` balanced dev samples)**:
  - **Multimodal**: Accuracy `0.8500`, Balanced Accuracy `0.8500`, ROC-AUC `0.9380`
  - **Image-only (blank caption)**: Accuracy `0.8200`, Balanced Accuracy `0.8200`, ROC-AUC `0.8654`
  - **Text-only (blank 256×256 gray image)**: Accuracy `0.5500`, Balanced Accuracy `0.5500`, ROC-AUC `0.5398`
- **Difficult Cases (`reports/stage_b_difficult_cases.json`, `15` cases)**:
  - `5` matched expected verdicts (`DC01` pristine `REAL`, `DC02` & `DC14` face-swap `FAKE`, `DC08` natural `REAL`, `DC12` missing image `UNCERTAIN`), `2` differed (`DC10` out-of-domain NC image flagged `FAKE`; `DC13` pristine abstained safely as `UNCERTAIN`), and `8` were open/edge-case scenarios (`DC07` AI-generated image with honest caption returned `REAL` with synthetic-origin caveat; `DC09` NC mismatch returned `REAL` with contextual-mismatch caveat).
- **Human Review Items**: Human evaluation of `stage_b_difficult_cases.json` explanations and `stage_a_failure_cases.json` remains **PENDING human review**.

---

## 6. Verification & Regression Tests

- `tests/test_stage_b.py`: **`27 passed, 0 failed`** (`38–40 s`), covering calibration parameter validity, zero group overlap between `dgm4_hammer_cal_v1.csv` and `dgm4_test_donor_disjoint_v1.csv`, frozen checkpoint SHA-256 verification, `VerificationEngine` smoke & missing-input tests, and `InferenceContract` JSON round-trip.
