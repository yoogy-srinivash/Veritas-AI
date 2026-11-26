# Stage A — Consolidated Model & Dataset Audit

**Project Status:** Stage A complete as a research & engineering milestone. **Not production-ready**; human annotation verification remains **PENDING**, calibration/abstention (`Stage B`) has not run, and locked final DGM4 & NewsCLIPpings test partitions remain untouched (`test_predictions_accessed = false`).

---

## 1. DGM4 Manipulation Detection Experiments (`Phases A1–A3`, Frozen in `A4`)

- **Dataset Integrity & Leakage Fixes:** Frozen `dgm4_v1` total `14,946` (`10,450` orig train -> `9,779` clean `eligible_train` across `9,352` connected groups after excluding `125` eval donor/target overlaps and calibration reserves; `2,250` `val_full` and `2,233` strict `val_donor_disjoint`; `497` clean calibration reserve `dgm4_cal_clean_v1.csv` after excluding `3` pilot-donor overlaps in Phase A4; `2,246` locked `dgm4_test_dgm4_v1.csv` and `2,229` strict metadata-only `dgm4_test_donor_disjoint_v1.csv`).
- **Validation Performance (`n=2,250`, 759 `orig` / 1,491 `manipulated`):**

| Model / Baseline | Accuracy | Bal Acc | Macro F1 | ROC-AUC | PR-AUC | `orig` Recall | `manip` Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B0_train_majority` / `Control_random_labels_M1` | 0.3373 / 0.4942 | 0.5000 / 0.5049 | 0.2522 / 0.4853 | 0.5000 / 0.5139 | 0.6627 / 0.6647 | 1.0000 / 0.5375 | 0.0000 / 0.4722 |
| `B1_tfidf_lr` (text TF-IDF) | 0.4933 | 0.5252 | 0.4906 | 0.5415 | 0.6954 | 0.6232 | 0.4272 |
| `B2_clip_text_lr` | 0.5173 | 0.5433 | 0.5128 | 0.5468 | 0.6927 | 0.6232 | 0.4634 |
| `B3_clip_image_lr` | 0.6387 | 0.6433 | 0.6244 | 0.6979 | 0.8307 | 0.6574 | 0.6291 |
| `M1_linear_3073` | 0.6662 | 0.6867 | 0.6574 | 0.7485 | 0.8602 | 0.7497 | 0.6237 |
| **`M1_ref_256_64_unscaled`** | **0.6964** | 0.6846 | **0.6746** | 0.7560 | 0.8664 | 0.6482 | **0.7210** |
| **`M1_reg_128_32_scaled`** | 0.6738 | **0.6989** | 0.6662 | 0.7577 | **0.8720** | **0.7760** | 0.6217 |
| **`M1_single_128_scaled`** | 0.6769 | 0.6980 | 0.6682 | **0.7579** | 0.8687 | 0.7628 | 0.6331 |
| `M2_decision_clip` (`p_img`, `p_txt`, `cos`) | 0.6556 | 0.6770 | 0.6472 | 0.7455 | 0.8586 | 0.7431 | 0.6110 |

- **Auxiliary Subtask Heads (`val_full`):** `aux_visual_lr` (`visual_labels`, support `1,036`/`1,214`): Accuracy `0.6938`, ROC-AUC `0.7785`; `aux_textual_lr` (`textual_labels`, support `1,653`/`597`): Accuracy `0.6476`, ROC-AUC `0.6734`.
- **Learning Curves (`2,500 -> 5,000 -> 9,779`):** `M1_ref_256_64_unscaled` improves monotonically in ROC-AUC (`0.6990 -> 0.7300 -> 0.7560`) and Macro F1 (`0.6340 -> 0.6546 -> 0.6746`), consistently outperforming every unimodal baseline (`+0.0581` ROC-AUC over best unimodal `B3_clip_image_lr`).
- **Manipulation Subtype Breakdown (`M1_reg_128_32_scaled` vs `M1_ref_256_64_unscaled`):**
  - Strong on compound/swap categories (`face_attribute&text_swap`: `0.8878` / `0.9592`; `face_swap&text_swap`: `0.8559` / `0.8390`; `text_swap`: `0.8290` / `0.8238`).
  - Weak on subtle localized visual swaps (`face_swap`: `0.4723` / `0.6099`, `face_attribute`: `0.5627` / `0.7076`) and subtle sentiment text edits (`text_attribute`: `0.5714` / `0.6310`), since global CLIP `ViT-L/14` embeddings pool over whole images/clauses.
- **False-Positive Limitations & Genuine Modality Dependence:**
  - Regularization + scaling (`M1_reg_128_32_scaled`) reduced pristine FP rate from `35.18%` (`267/759`, `125` high-confidence FPs `>=0.70` in `M1_ref`) to **`22.40%`**.
  - Zero-input/permutation ablations on `M1_ref`: removing image collapses Macro F1 `0.6746 -> 0.3986` (`AUC 0.5345`); removing text collapses Macro F1 `-> 0.4475` (`AUC 0.6770`); shuffling captions shifts predictions by `0.3580` mean abs prob (`AUC 0.6124`); `40`-anchor contrasting pairs shifted score up on unrelated captions in `95.0%` of anchors (`mean prob 0.3952 -> 0.9301`).

---

## 2. UniversalFakeDetect Synthetic-Image Experiments (`Phase A4`)

- **GenImage Subset (`2,396` deduplicated images: `1,200` JPEG natural / `1,196` PNG synthetic across 8 generators):** Severe format asymmetry (`100%` JPEG natural vs `100%` PNG synthetic) and native size differences (`128x128` BigGAN to `1024x1024` Midjourney) required controlled `JPEG QF=96` + `256–600 px` evaluation.
- **Raw vs Bias-Controlled Performance:**
  - Raw (`t=0.50`): Accuracy `0.6891`, Bal Acc `0.6886`, Macro F1 `0.6601`, **ROC-AUC `0.8745`** (`CI [0.8607, 0.8874]`), PR-AUC `0.8806`, Real recall `0.9792`, **Synthetic recall `0.3980`** (`25` real FPs, `720` synthetic FNs).
  - JPEG `QF=96` unbiased-aligned (`t=0.50`): Accuracy `0.6306`, **ROC-AUC `0.8405`**, Real recall `0.9875`, Synthetic recall `0.2726`. Size-matched `256–600 px` (`n=1,988`) raw ROC-AUC `0.8877`, QF=96 ROC-AUC `0.8458`.
- **Threshold Sensitivity (Not Probability Calibration):** Dev-half selected `t=0.10` raised held-out (`n=1,198`) balanced accuracy `0.6741 -> 0.7536`, Macro F1 `0.6468 -> 0.7499`, but synthetic recall still reached only `58.97%` (`91.75%` real recall).
- **Per-Generator Heterogeneity (`t=0.50`):** High AUC/recall on `BigGAN` (`0.9666` AUC / `0.7400` fake recall) and `VQDM` (`0.9595` / `0.6400`), weak fake recall on `ADM` (`0.7875` AUC / **`0.1000` fake recall**), `Midjourney` (`0.7459` / **`0.2133`**), `SD v1.4` (`0.8572` / `0.2733`), `glide` (`0.8747` / `0.3533`), `wukong` (`0.9165` / `0.4041`), `SD v1.5` (`0.8939` / `0.4600`).
- **Perturbation Degradation & Limitations:** `QF=70` (`0.7926` AUC), `QF=50` (`0.7398` AUC), `resize_224_square` (`0.7920` AUC), `Gaussian blur sigma=2` (`0.7076` AUC); `off_center_crop_224` (`0.8781` AUC). Does not cover 2024–2026 generators (`Flux`, `SD3`, `Midjourney v6+`, etc.). Improvement experiment proposed in [SYNTHETIC_DETECTOR_IMPROVEMENT_PROPOSAL.md](file:///D:/VeritasAI/docs/SYNTHETIC_DETECTOR_IMPROVEMENT_PROPOSAL.md).

---

## 3. NewsCLIPpings Consistency Extension (`Phase A5`)

- **Acquisition & Cross-Dataset Leakage Prevention:** Selecting from all 5 official `g-luo/news_clippings` subsplits (`merged_balanced` prioritized + `person_sbert_text_text`, `scene_resnet_place`, `semantics_clip_text_image`, `semantics_clip_text_text`) using **100% local `DGM4/origin/*.zip` images** yielded **`2,759` clean balanced pairs** (`train=1,469`, `val=446`, `cal=347`, `test=497` locked for Stage B; `2,135` unique images, `1,389` unique captions; `0` truncated captions `>77` tokens).
  - Verified **`0` overlaps** with ALL DGM4 splits (`pilot`, `eligible_train`, `cal_clean`, `val`, `test`) on IDs, SHA-256, pHash, and normalized captions; **`0` overlaps** with `VERITE` normalized captions; and **`0` cross-partition violations** across `train`/`val`/`cal`/`test`.
- **Consistency Evaluation on `newsclippings_val_v1.csv` (`n=446`: `223` matched / `223` mismatched):**

| Model / Baseline | Accuracy | Bal Acc | Macro F1 | ROC-AUC | PR-AUC | Matched Rec | Mismatch Rec | Hard Mismatch Rec | `person_sbert` Rec (`n=20`) | Same-Cap Rank Acc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Uni_image_only_lr` (diagnostic) | 0.5067 | 0.5067 | 0.5067 | 0.4968 | 0.4926 | 0.5022 | 0.5112 | 0.4375 | — | 0.4910 |
| `Uni_text_only_lr` (diagnostic) | 0.5000 | 0.5000 | 0.4999 | 0.5001 | 0.5005 | 0.5157 | 0.4843 | 0.5446 | — | 0.0180 |
| **`C0_clip_cosine_dev_thresh`** (`th=0.385`) | **0.8027** | **0.8027** | **0.8021** | **0.8745** | **0.8904** | **0.8565** | **0.7489** | **0.7589** | 0.3000 | **0.8919** |
| `C1_linear_3073` | 0.7825 | 0.7825 | 0.7817 | 0.8471 | 0.8576 | 0.8430 | 0.7220 | 0.7232 | 0.4500 | 0.8604 |
| **`C2_mlp_128_scaled`** | 0.7870 | 0.7870 | 0.7864 | 0.8435 | 0.8543 | 0.8386 | 0.7354 | 0.7500 | **0.6000** | 0.8649 |
| `Diagnostic_DGM4_M1_reg_cross_task` | 0.7063 | 0.7063 | 0.7055 | 0.7469 | 0.7678 | 0.7578 | 0.6547 | 0.6964 | 0.5500 | 0.7748 |

- **Evidence of Genuine Multimodal Learning:** Both unimodal baselines perform at exact chance (`0.4968` and `0.5001` ROC-AUC), proving the task cannot be solved from image or caption alone. `C0` achieves the strongest overall discrimination (`0.8745` ROC-AUC, `89.19%` same-caption pairwise ranking, `87.50%` same-image pairwise ranking), while `C2_mlp_128_scaled` retains `0.7864` Macro F1 and **doubles recall on `person_sbert_text_text` same-person contextual swaps (`60.00%` vs `30.00%`)**. Comparing DGM4's `M1_reg` (`0.7469` AUC) confirms DGM4 manipulation and NewsCLIPpings out-of-context mismatch are distinct tasks.

---

## 4. Remaining Stage A Limitations (Explicit Disclaimers)

1. **Localized Face Manipulation:** Global CLIP pooling limits subtle `face_swap` (`47.23%` in `M1_reg`) and `face_attribute` (`56.27%`) recall without dedicated facial-region detectors.
2. **Subtle Text Manipulation:** `text_attribute` sentiment/entity flips remain difficult (`57.14%` recall in `M1_reg`, `0.6734` AUC for `aux_textual_lr`).
3. **Synthetic-Image False Negatives & Modern Generators:** Frozen UFD misses `60.20%` of raw synthetic GenImage images at `t=0.50` (`90%` of `ADM`, `78.67%` of `Midjourney`) and has unknown accuracy on 2024–2026 generators (`Flux`, `SD3`, `MJ v6+`). Low UFD score does **not** certify authenticity.
4. **Hard Plausible Contextual Mismatches:** Even dedicated consistency classifiers misclassify `~40%–70%` of subtle same-person (`person_sbert_text_text`) mismatches (`2_genuine_plausible_incorrect_caption` yielded `mismatch=0.3882`, `cos=0.2712`).
5. **No External Factual Verification:** Visual-linguistic coherence cannot verify dates, statistics, quotes, or historical facts without retrieval (`7_specific_external_evidence_claim`).
6. **Human Annotation Review Pending:** Visual inspection logs (`reports/sample_visualization.html`, `reports/contrasting_anchors_40.csv`, `reports/stage_a_failure_cases.json`) remain **`PENDING`** human sign-off.
