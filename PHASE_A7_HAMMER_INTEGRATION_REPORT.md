# Phase A7 — HAMMER Integration & Final Architecture Simplification Report

## 1. Executive Summary

Phase A7 simplifies the active verification pipeline into a clean, three-component multimodal architecture anchored by the official pretrained **HAMMER** model (`rshaojimmy/MultiModal-DeepFake`), paired with our project-trained **AI-generated image detector** (`A6_Syn_MLP_128_NormCLIP`) and **contextual consistency detector** (`C0_cosine_lr`) sharing a single frozen `CLIP ViT-L/14` backbone.

All Phase A0–A6 research checkpoints, manifests, and experimental results remain frozen and preserved. Stage B calibration, blind final test evaluation, `VERITE` evaluation, and frontend development were **not** started.

---

## 2. Official HAMMER Acquisition, Provenance & Integrity

- **Upstream Repository**: `https://github.com/rshaojimmy/MultiModal-DeepFake.git`
  - Local path: `third_party/MultiModal-DeepFake`
  - Pinned commit: `33fc04f3a1f550f923848737c864eea32556f699`
  - License: `S-Lab License 1.0` (non-commercial research and academic use)
- **Official Trained Checkpoint**: `checkpoints/HAMMER_checkpoint_best.pth`
  - Exact size: `3,725,369,148` bytes (~3.47 GB)
  - SHA-256: `edb26f1ea2787119089437c21ac912706f4a59bfcd530ec7af1e06e40ae5d85e`
  - State-dict keys: `891` keys verified, including `visual_encoder.*`, `text_encoder.*`, `it_cross_attn.*`, `aggregator.*`, `itm_head.*`, `cls_head.*`, and `bbox_head.*` (confirming this is the trained HAMMER checkpoint and **not** `ALBEF_4M.pth`).
- **Environment Compatibility**:
  - Installed `timm==1.0.31` in `D:\VeritasAI\.venv` alongside `torch==2.6.0+cu124` and `transformers==4.57.6`.
  - Applied import-time compatibility shims in `src/models/hammer_adapter.py` (`transformers.pytorch_utils` helpers + `add_code_sample_docstrings` stub) so `third_party/MultiModal-DeepFake` runs cleanly without modifying upstream files.

---

## 3. RTX 4050 (6 GB VRAM) Runtime Benchmark (Batch Size = 1)

| Configuration | Latency (ms/sample) | Peak Allocated VRAM (MB) | Notes |
| --- | ---: | ---: | --- |
| `HAMMERAdapter` (FP32) | 174.25 | 1,831.59 | Reference precision |
| `HAMMERAdapter` (FP16 autocast) | 142.65 | 2,288.56 | `max_abs_diff <= 1.67e-07` vs FP32 |
| **Full `StageAVerificationPipeline(preset="phase_a7")`** | **343.69** | **3,112.31** | HAMMER + shared CLIP ViT-L/14 + `A6_Syn` + `C0` |

Peak VRAM (`3,112.31 MB`) fits comfortably inside the RTX 4050's 6 GB VRAM without requiring CPU offloading.

---

## 4. DGM4 Training-Data Overlap & Development Validation

### 4.1 Overlap Audit vs. HAMMER Official `metadata/train.json`

| Manifest | Rows | Exact `image_path` in `train.json` | `original_image_id` in `train.json` | Implication |
| --- | ---: | ---: | ---: | --- |
| `dgm4_val_dgm4_v1.csv` | 2,250 | **0** (all from `val.json`) | **0** | Valid out-of-training evaluation for HAMMER |
| `dgm4_test_dgm4_v1.csv` | 2,246 | **0** (all from `test.json`) | **0** | Valid out-of-training blind test for Stage B/C |
| `dgm4_cal_clean_v1.csv` | 497 | **497** | **497** | **Must NOT** be used to calibrate HAMMER in Stage B |

### 4.2 HAMMER Validation on `dgm4_val_dgm4_v1.csv` (`n = 2,250`)

- **Accuracy**: `0.8596` (vs. `0.7027` in Phase A6, `0.6964` in Stage A)
- **Balanced Accuracy**: `0.8238` (vs. `0.7407` in Phase A6)
- **Macro F1**: `0.8362` (vs. `0.6980` in Phase A6)
- **ROC-AUC**: `0.9299` (vs. `0.7987` in Phase A6)
- **Manipulated Precision / Recall**: `0.8651` / `0.9336` (`1,392 / 1,491`)
- **Pristine Recall (Specificity)**: `0.7141` (`542 / 759`; `217` pristine false positives at raw threshold `0.5`)
- **Per-Category Accuracy / Recall**:
  - `face_swap` (`n=487`): `0.9343`
  - `face_attribute` (`n=407`): `0.9435`
  - `text_swap` (`n=193`): `0.8756`
  - `text_attribute` (`n=84`): `0.8452`
  - Combined (`face_*&text_*`, `n=320`): `0.9661` – `0.9898`
  - `orig` (`n=759`): `0.7141`

### 4.3 Nine Development Scenario Checks (`reports/a7_hammer_localization_examples.json`)

- **Correct pair (`orig`)**: `manipulation_prob_raw = 2e-06`, `synthetic_image_prob_raw = 0.0`, empty bbox/tokens.
- **Face swap (`face_swap`)**: `manipulation_prob_raw = 0.999996`, `face_swap = 0.999979`, localized bbox `[115.09, 74.62, 153.66, 121.88]`.
- **Face attribute (`face_attribute`)**: `manipulation_prob_raw = 0.999999`, `face_attribute = 0.999969`, localized bbox `[205.95, 49.65, 263.99, 123.05]`.
- **Text swap (`text_swap`)**: `manipulation_prob_raw = 0.999997`, `text_swap = 0.999898`, flagged swapped words.
- **Subtle text edit (`text_attribute`)**: `manipulation_prob_raw = 0.999999`, `text_attribute = 0.999938`, pinpointed edited token `"lost"` (`prob = 0.99984`).
- **Combined (`face_swap&text_swap`)**: `face_swap = 0.999975`, `text_swap = 0.999011`, localized both face bbox and swapped tokens.
- **NewsCLIPpings mismatch (`nc_val_233688_757909_1`)**: `manipulation_prob_raw = 0.000116` (no false manipulation alarm), `clip_cosine_similarity = 0.27123`, `image_text_mismatch_prob_raw = 0.388239`.
- **JPEG QF=70 recompressed `orig` (`orig_qf70`)**: `manipulation_prob_raw` jumped from `2e-06` to `0.999975` (`face_swap = 0.998012`), revealing sensitivity to JPEG recompression artifacts that Stage B calibration/abstention must account for.
- **Honestly disclosed AI artwork (`Midjourney`)**: `synthetic_image_prob_raw = 1.0`, `manipulation_prob_raw = 0.000673`.

---

## 5. Phase A6 Evaluation Corrections (`reports/a7_evaluation_corrections.json`)

1. **GenImage Unseen Split Consistency**: Verified `0` SHA-256 overlap and `0` ID overlap between `genimage_a6_val_unseen_v2.csv` (`1,040`) and locked `genimage_a6_test_unseen_v2.csv` (`1,040`), and confirmed `data/cache/embeddings/genimage_a6_v2_dev_features.npz` contains only train/val keys.
2. **Stage A Baseline Clarification**: Separated `M1_ref_256_64_unscaled` (Macro F1 lead: Acc `0.6964`, BalAcc `0.6846`, Macro F1 `0.6746`, AUC `0.7560`, Pristine Recall `0.6482`) from `M1_reg_128_32_scaled` (BalAcc lead: Acc `0.6738`, BalAcc `0.6989`, Macro F1 `0.6662`, AUC `0.7577`, Pristine Recall `0.7760`).
3. **Gaussian Blur & Resize Specificity Degradation**: Documented `A6_Syn_MLP_128_NormCLIP` natural-image specificity dropping to `27.50%` (`val_unseen` `blur1`, AUC `0.7773`) and `36.72%` (`val_seen` `blur1`, AUC `0.8813`), and `69.81%` (`val_unseen` `resize224`).

---

## 6. Stage B Readiness

- `StageAVerificationPipeline(preset="phase_a7")` keeps `verdict=None`, `calibrated_confidence=None`, and `explanation=None`.
- Before Stage B calibration, a dedicated **HAMMER-disjoint DGM4 calibration split** must be carved from `dgm4_val_dgm4_v1.csv` / `metadata/val.json` (not `dgm4_cal_clean_v1.csv`), and `A6_Syn_MLP_128_NormCLIP` + HAMMER JPEG/blur sensitivity must be handled via calibration and abstention rules.
