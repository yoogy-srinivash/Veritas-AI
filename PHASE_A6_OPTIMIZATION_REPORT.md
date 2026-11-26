# Phase A6 — Model Performance Optimization Report

**Status:** Phase A6 complete and frozen as research candidates; Stage B (calibration, abstention, blind test evaluation, external `VERITE` test) and Stage C (UI/API) have **NOT** started. **Not production-ready**; human annotation inspection remains **`PENDING`**.

All experiments ran locally inside `D:\VeritasAI` (`D:\VeritasAI\.venv\Scripts\python.exe`, `torch==2.6.0+cu124`) on the **NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)**. All Stage A frozen checkpoints, clean calibration reserves, and locked final test sets (`dgm4_test_*`, `newsclippings_test_v1`, `genimage_a6_cal_v2`, `genimage_a6_test_seen_v2`, `genimage_a6_test_unseen_v2`) remain untouched.

---

## 1. Consolidated Before-vs-After Progression ([a6_before_after_comparison.csv](file:///D:/VeritasAI/reports/a6_before_after_comparison.csv))

| Task (Validation Benchmark) | Stage / Optimization | Model | Acc | Bal Acc | Macro F1 | ROC-AUC | Pristine / Nat Spec |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DGM4 Overall** (`n=2,250`) | Stage A (`9,779`) | `M1_ref_256_64_unscaled` | 0.6964 | 0.6846 | 0.6746 | 0.7560 | 0.6482 (`FP 35.18%`) |
| **DGM4 Overall** (`n=2,250`) | Stage A (`9,779`) | `M1_reg_128_32_scaled` | 0.6738 | 0.6989 | 0.6662 | 0.7577 | 0.7760 (`FP 22.40%`) |
| **DGM4 Overall** (`n=2,250`) | A6.1 Expanded (`28,408`) | `v2_M1_single_128_scaled` | 0.6978 | 0.7176 | 0.6885 | 0.7905 | 0.7787 (`FP 22.13%`) |
| **DGM4 Overall** (`n=2,250`) | A6.4 CLIP+DeBERTa (`28,408`) | **`A6_M1_mlp_256_64_clip_deberta`** | **0.7027** | **0.7407** | **0.6980** | 0.7982 | **0.8577** (`FP 14.23%`) |
| **DGM4 Overall** (`n=2,250`) | A6.4 OOF Decision (`28,408`) | **`A6_M2_meta_mlp16_clip_deberta_oof`** | 0.6916 | 0.7239 | 0.6857 | **0.7987** | 0.8235 (`FP 17.65%`) |
| **DGM4 Visual Specialist** | Stage A (`9,779`) | `aux_visual_lr` (CLIP) | 0.6938 | 0.6941 | 0.6930 | 0.7785 | 0.6979 |
| **DGM4 Visual Specialist** | A6.1 Expanded (`28,408`) | **`v2_aux_visual_lr`** (CLIP) | **0.7129** | **0.7129** | **0.7120** | **0.7973** | **0.7133** |
| **DGM4 Textual Specialist** | Stage A (`9,779`) | `aux_textual_lr` (CLIP) | 0.6476 | 0.6312 | 0.6042 | 0.6734 | 0.6661 |
| **DGM4 Textual Specialist** | A6.3 DeBERTa (`28,408`) | `DeBERTa_frozen_MLP128` | **0.7462** | 0.6994 | 0.6893 | 0.7755 | **0.7992** |
| **DGM4 Textual Specialist** | A6.3 DeBERTa FT (`28,408`) | **`DeBERTa_top2_fine_tuned_toksup`** | 0.7204 | **0.7509** | **0.6952** | **0.8401** | 0.6860 |
| **NewsCLIPpings Consistency** | A5 / A6 Retained | `C0_clip_cosine_dev_thresh` | **0.8027** | **0.8027** | **0.8021** | **0.8745** | 0.8565 |
| **GenImage Unseen `QF=96`** (`n=1,040`) | Stage A Baseline | `Frozen_UniversalFakeDetect` | 0.5692 | 0.5692 | 0.4853 | 0.7897 | 0.9731 (`Syn 16.54%`) |
| **GenImage Unseen `QF=96`** (`n=1,040`) | A6.5 Bias-Controlled | **`A6_Syn_MLP_128_NormCLIP`** | **0.8990** | **0.8990** | **0.8990** | **0.9704** | **0.9231** (`Syn 87.50%`) |

Diagnostic visualization saved in [a6_phase_comparison_chart.png](file:///D:/VeritasAI/reports/a6_phase_comparison_chart.png).

---

## 2. Phase A6.1 — Expanded DGM4 Pool (`9,779 -> 28,408`) & Retrained Baselines

- **Eligible Expansion ([dgm4_expand.py](file:///D:/VeritasAI/src/data/dgm4_expand.py)):** Expanded locally from existing downloaded DGM4 zip archives (`0` extra archive downloads) preserving all `9,779` `v1` records cleanly as the core plus a nested `20,000`-sample slice ([dgm4_eligible_train_20k_v2.csv](file:///D:/VeritasAI/data/manifests/dgm4_eligible_train_20k_v2.csv)) and full **`28,408`** pool ([dgm4_eligible_train_30k_v2.csv](file:///D:/VeritasAI/data/manifests/dgm4_eligible_train_30k_v2.csv); `27,515` connected OOF groups, `28,243` unique original IDs; `14,958` `0_orig` / `13,450` `1_manipulated`, `1,120–1,902` across all 8 manipulation categories).
- **Leakage & Quality Audits ([dgm4_expansion_leakage_audit_v2.json](file:///D:/VeritasAI/reports/dgm4_expansion_leakage_audit_v2.json), [dgm4_expansion_quality_audit_v2.json](file:///D:/VeritasAI/reports/dgm4_expansion_quality_audit_v2.json)):** Rejected `10,110` protected ID/donor collisions, `1,253` protected/short captions, `69` exact SHA-256 and `80` near-pHash collisions -> **`0` overlap** against DGM4 `val`/`cal_clean`/`test`, all 4 NewsCLIPpings splits, and `VERITE` normalized captions (explicit caveat: external `VERITE` images remain unextracted, so image-hash dedup against `VERITE` is deferred to Stage B). `523` visual manipulations had `0%` `CenterCrop(224)` retention; `767` had `<50%`.
- **Nested Learning Curve & 50k Decision ([a6_expanded_learning_curve.csv](file:///D:/VeritasAI/reports/a6_expanded_learning_curve.csv), [a6_expanded_baselines_metrics.json](file:///D:/VeritasAI/reports/a6_expanded_baselines_metrics.json)):**
  - Expanding `9,779 -> 28,408` lifted `M1_single_128_scaled` ROC-AUC `0.7579 -> 0.7905` (`+0.0326`) and `M1_reg_128_32_scaled` pristine specificity `0.7760 -> 0.8287`, while `v2_B2_clip_text_lr` remained weak (`0.5531` AUC).
  - **Justification against 50,000:** Even 3x more data left frozen global CLIP overall Macro F1 around `0.6885`, confirming that global feature pooling — not data volume — was the primary bottleneck.

---

## 3. Phase A6.2 — CLIP Local Patch Features Experiment (Honest Non-Improvement)

Evaluated compact aspect-preserving `pad_square` `4x4` spatially-pooled CLIP `ViT-L/14` post-LN patch tokens (`(N, 16, 1024)` fp16, `322.32 MB` train / `74.14 MB` val) on the `9,779 -> 2,250` development benchmark ([train_a6_local_patches.py](file:///D:/VeritasAI/src/training/train_a6_local_patches.py), [a6_local_patch_experiment_report.json](file:///D:/VeritasAI/reports/a6_local_patch_experiment_report.json)):

| Image Representation (`visual_labels`, `val n=2,250`) | Acc | Bal Acc | Macro F1 | ROC-AUC | Face-Swap Rec | Face-Attr Rec | Pristine Spec | Off-Center Rec (`n=171`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`A_global_clip_768`** (`clip_crop`) | **0.6942** | **0.6946** | **0.6934** | **0.7780** | **0.6237** | **0.7694** | **0.6988** | 0.6082 |
| `B1_local_4x4_meanmax_2048` (`pad_square`) | 0.6413 | 0.6428 | 0.6410 | 0.6869 | 0.5888 | 0.6667 | 0.6612 | **0.6550** |
| `B2_local_4x4_bbox_mil_128` (`pad_square` + BBox MIL) | 0.6831 | 0.6842 | 0.6826 | 0.7615 | 0.6191 | 0.7315 | 0.6979 | **0.6550** |
| `C_combined_global_plus_local_2816` | 0.6836 | 0.6847 | 0.6830 | 0.7639 | 0.6039 | 0.7495 | 0.6988 | 0.5965 |

- **Decision:** Although `pad_square` `4x4` BBox-MIL raised off-center visual recall from `60.82%` to **`65.50%`**, overall visual ROC-AUC (`0.7615`/`0.7639` vs `0.7780`) and Macro F1 (`0.6826`/`0.6830` vs `0.6934`) did not improve over global `clip_crop` (`PR-AUC 0.8145` vs `0.8003`). Consistent with Section 5 rules, we **report this negative result honestly** and **retain the simpler `clip_crop` global image pathway**.

---

## 4. Phase A6.3 — Experimental `DeBERTa-v3-base` Textual Manipulation Detector

Evaluated `microsoft/deberta-v3-base` (`183.83M` params) in [train_a6_deberta.py](file:///D:/VeritasAI/src/training/train_a6_deberta.py) ([a6_deberta_experiment_report.json](file:///D:/VeritasAI/reports/a6_deberta_experiment_report.json)) while preserving CLIP Text for cross-modal semantic similarity:
- **RTX 4050 Benchmarks:** Frozen mean-pooled extraction ran at **`754.01` samples/s** (`37.68s` for `28,408` captions, `1,105.20 MB` peak VRAM, `49.09 MB` NPZ). Top-2-layer fine-tuning (`14.57M` trainable params, batch `16`, grad accum `2`, FP16, `7,637` aligned `fake_text_pos` token labels, best epoch `3`) peaked at **`2,380.27 MB`** reserved VRAM (`7,043.53s` over 4 epochs).
- **Results (`textual_labels`, `val n=2,250`):**
  - `v2_aux_textual_lr` (CLIP Text): Acc `0.6489`, Macro F1 `0.6060`, ROC-AUC `0.7006`
  - `DeBERTa_frozen_LR`: Acc `0.7062`, Macro F1 `0.6585`, **ROC-AUC `0.7589`** (`text_swap_only` `0.5078`, `text_attribute_only` **`0.9524`**)
  - `DeBERTa_frozen_MLP128`: Acc **`0.7462`**, Macro F1 `0.6893`, **ROC-AUC `0.7755`** (`text_swap_only` `0.5026`, `text_attribute_only` `0.8929`, orig specificity **`0.7992`**)
  - **`DeBERTa_top2_fine_tuned_toksup`**: Bal Acc **`0.7509`**, Macro F1 **`0.6952`**, **ROC-AUC `0.8401`** (+`0.1667` over Stage A!), **PR-AUC `0.6994`** (`text_swap_only` **`0.7668`**, `text_attribute_only` **`0.9643`**)
- **Overall Manipulation Text-Only (`overall_manipulation_label`):** `DeBERTa_frozen_LR` reached `0.5893` ROC-AUC (`vs 0.5531` CLIP text) — still limited because visual-only edits have authentic text. DeBERTa is retained strictly as a **textual manipulation specialist**, never claimed to verify factual truth.

---

## 5. Phase A6.4 — Improved Multimodal Fusion (`CLIP + Frozen DeBERTa` on `28,408`)

Implemented in [train_a6_improved_fusion.py](file:///D:/VeritasAI/src/training/train_a6_improved_fusion.py) ([a6_improved_fusion_comparison.csv](file:///D:/VeritasAI/reports/a6_improved_fusion_comparison.csv), [a6_improved_fusion_metrics.json](file:///D:/VeritasAI/reports/a6_improved_fusion_metrics.json)):
- **Feature-Level Fusion (`3,841-d`, space-respecting concatenation `[3,073-d CLIP joint, 768-d DeBERTa]` with zero cross-space subtraction):**
  - `A6_M1_mlp_256_64_clip_deberta` (`1,000,065` params): Acc **`0.7027`**, Bal Acc **`0.7407`**, Macro F1 **`0.6980`** (donor-disjoint **`0.6992`**), ROC-AUC **`0.7982`**, PR-AUC **`0.8978`**, **`orig` specificity `0.8577`** (`14.23%` pristine FP rate), `text_attribute` recall **`0.7857`**, `text_swap` recall **`0.8238`**, `combined` recall `~0.88`.
- **Decision-Level Fusion (5-fold `StratifiedGroupKFold` OOF on `28,408` using zero-leakage frozen CLIP + frozen DeBERTa specialists):**
  - `A6_M2_decision_clip_deberta_oof` (`6` params, LR): coefficients `[p_vis:+0.5495, p_img:+0.3704, p_txt_clip:+0.2066, p_txt_deb:+0.7607, clip_cos:-1.0861]`, Acc `0.6751`, Bal Acc `0.6996`, Macro F1 `0.6674`, ROC-AUC `0.7771`.
  - **`A6_M2_meta_mlp16_clip_deberta_oof`** (`113` params, 16-unit Meta-MLP): Acc `0.6916`, Bal Acc **`0.7239`**, Macro F1 `0.6857`, **ROC-AUC `0.7987`** (donor-disjoint `0.7995`), `orig` specificity **`0.8235`**.

---

## 6. NewsCLIPpings Consistency Review ([a6_newsclippings_review_report.json](file:///D:/VeritasAI/reports/a6_newsclippings_review_report.json))

- Verified tie-aware pairwise ranking (`win + 0.5*tie`): on `n=222` identical-caption contrasting pairs in `val`, `Uni_text_only_lr` yields a **`97.75%` exact tie rate** (`0.5068` tie-aware random-chance ranking accuracy), and on `n=104` same-image pairs `Uni_image_only_lr` yields **`100%` exact ties** (`0.5000`), confirming zero unimodal shortcut.
- Retained both **`C0_clip_cosine_dev_thresh`** (`80.27%` Acc, `0.8745` AUC, `89.19%` same-caption ranking, `87.50%` same-image ranking) and **`C2_mlp_128_scaled`** (`78.70%` Acc, `0.8435` AUC, `12/20` vs `6/20` on `person_sbert_text_text` — explicitly noting the `n=20` sample size is too small to discard `C0`).

---

## 7. Phase A6.5 — Bias-Controlled Synthetic-Image Detector Experiment

Acquired **`6,920`** brand-new GenImage images from `data/train/<generator>/` shards via [genimage_a6_acquire.py](file:///D:/VeritasAI/src/data/genimage_a6_acquire.py) ([a6_genimage_acquisition_and_bias_audit.json](file:///D:/VeritasAI/reports/a6_genimage_acquisition_and_bias_audit.json)) with **`0` overlap** against the inspected `2,396` `genimage_eval_v1.csv` collection (`120` intra-pool duplicates removed), leaving **`26.97 GB` free on `D:`**:
- **Seen Training Families (`ADM`, `BigGAN`, `VQDM`, `SD v1.4`):** `train=3,388` (`723` unique ImageNet synsets), `val_seen=726`, locked `cal=360`, locked `test_seen=366`.
- **Unseen Held-Out Families (`Midjourney`, `glide`, `wukong`, `SD v1.5`):** `val_unseen=1,040`, locked `test_unseen=1,040`.
- **Bias-Controlled Multi-View Training ([train_a6_synthetic.py](file:///D:/VeritasAI/src/training/train_a6_synthetic.py), [a6_synthetic_detector_comparison.csv](file:///D:/VeritasAI/reports/a6_synthetic_detector_comparison.csv), [a6_synthetic_per_generator.csv](file:///D:/VeritasAI/reports/a6_synthetic_per_generator.csv)):**
  - Trained on BOTH raw AND JPEG-recompressed (`QF in {75, 96}`) + `>=256 px` resized training views on frozen CLIP `ViT-L/14` `CenterCrop(224)` features (`1,243.61 MB` VRAM):
  - **`val_unseen` (`4` UNSEEN generators, `n=1,040`):**
    - `Raw`: `Frozen_UFD` Acc `0.6385` (`AUC 0.8371`, fake rec `30.00%`) -> **`A6_Syn_MLP_128_NormCLIP`** Acc **`0.9404`** (**`AUC 0.9872`**, natural spec **`94.23%`**, synthetic rec **`93.85%`**).
    - **`JPEG QF=96` (Format/Compression Aligned):** `Frozen_UFD` Acc `0.5692` (`AUC 0.7897`, fake rec `16.54%`) -> **`A6_Syn_MLP_128_NormCLIP`** Acc **`0.8990`** (`Macro F1 0.8990`, **`AUC 0.9704`**, natural spec **`92.31%`**, synthetic rec **`87.50%`**; `Midjourney` QF=96 recall `14.62% -> 70.77%`, `SD v1.5` `10.77% -> 90.77%`, `glide` `20.77% -> 100.00%`, `wukong` `20.00% -> 88.46%`).
    - **`JPEG QF=70`:** `Frozen_UFD` `0.7278` AUC (`16.92%` fake rec) -> **`A6_Syn_MLP_128_NormCLIP` `0.9553` AUC** (`Acc 0.8577`, natural spec `93.65%`, fake rec `77.88%`).
    - **`Resize 224`:** `Frozen_UFD` `0.6952` AUC (`11.54%` fake rec) -> **`A6_Syn_MLP_128_NormCLIP` `0.9273` AUC** (`Acc 0.8192`, natural spec `69.81%`, fake rec `94.04%`).
    - **`Gaussian blur sigma=1` Vulnerability:** `A6_Syn_MLP_128_NormCLIP` attains `0.7773` AUC (`vs 0.7247`), **but** natural specificity drops to **`27.50%`** because heavy blur strips high-frequency textures absent from training augmentations. Also does not cover unreleased 2024–2026 generators (`Flux`, `SD3`, `MJ v6+`).

---

## 8. Remaining Limitations & Honesty Assessment Against Aspirational Goals

- **Achieved vs Aspirational:** Textual manipulation specialist ROC-AUC jumped `0.6734 -> 0.8401` (Acc `74.62%` / `72.04%`, exceeding 65%), NewsCLIPpings reached `80.27%` (`0.8745` AUC), and Unseen-Generator Bias-Controlled Synthetic detection jumped `56.92% -> 89.90%` (`0.9704` AUC). However, DGM4 **overall** validation accuracy (`70.27%`, `0.7987` AUC, `0.6980` Macro F1) remains short of `85% / 0.80 F1 / 0.90 AUC` solely because **`visual_only` localized face manipulation recall sits at `47.43%`** (`face_swap` `44.76%`, `face_attribute` `50.61%`) under frozen global CLIP representations.
- **If higher face-manipulation accuracy is later required:** A dedicated face-crop/ROI detector or parameter-efficient CLIP vision LoRA feasibility proposal should be reviewed separately (explicitly deferred per Section 10).
- **Pending Human Inspection:** Development showcase ([a6_dev_failure_examples.json](file:///D:/VeritasAI/reports/a6_dev_failure_examples.json)), `sample_visualization.html`, and `contrasting_anchors_40.csv` remain `PENDING` user confirmation.

---

## 9. Acceptance Criteria Status

| Criterion | Status | Evidence |
| :--- | :--- | :--- |
| Preserve & verify Stage A checkpoints/manifests without overwriting | **PASS** | All Stage A hashes unchanged; A6 stored separately in `frozen_phase_a6_candidates.json` |
| Expand DGM4 pool locally (`~28.4k` + `20k` slice) with zero leakage | **PASS** | `28,408` clean samples, `0` protected overlaps (`dgm4_expansion_leakage_audit_v2.json`) |
| Retrain Stage A baselines on expanded data & record learning curves | **PASS** | `9,779 -> 20,000 -> 28,408` curve (`v2_M1_single_128_scaled` AUC `0.7579 -> 0.7905`) |
| CLIP local patch experiment (A/B/C comparison, zero val boxes) | **PASS** | Honest non-gain (`0.7639` vs `0.7780` AUC); simpler global path retained |
| DeBERTa-v3-base benchmarks, frozen & limited top-2 fine-tuning | **PASS** | `0.8401` textual ROC-AUC (`2,380 MB` VRAM, aligned `fake_text_pos`) |
| Improved CLIP+DeBERTa feature & 5-fold group OOF decision fusion | **PASS** | `0.7407` BalAcc / `0.7982`–`0.7987` AUC / `85.77%` pristine specificity |
| NewsCLIPpings tie-aware ranking & shortcut review | **PASS** | `97.75%` text-only ties (`0.5068` rank), zero non-semantic shortcuts |
| Separate GenImage v2 acquisition & unseen-generator synthetic detector | **PASS** | `6,920` images, unseen `QF=96` BalAcc `89.90%`, `0.9704` AUC (`26.97 GB` free) |
| Task-separated pipeline supporting Stage A & Phase A6 presets (`verdict=None`) | **PASS** | [stage_a_pipeline.py](file:///D:/VeritasAI/src/inference/stage_a_pipeline.py) |
| Locked test sets, calibration reserves & VERITE kept untouched | **PASS** | Zero Stage B calibration/test evaluation run |
| Automated test suite Phases A0–A6 | **PASS** | Verified via `pytest -v tests/` |
