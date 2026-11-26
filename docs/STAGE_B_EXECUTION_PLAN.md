# Stage B — Execution Plan (Calibration, Blind Evaluation & Abstention)

**Prerequisites:** Phase A5 approval, confirmation of pending human sample inspections, and preservation of frozen Stage A checkpoints and locked test sets (`dgm4_test_dgm4_v1.csv`, `dgm4_test_donor_disjoint_v1.csv`, `newsclippings_test_v1.csv`).

## 1. Deployment Research-Candidate Selection
- Select among frozen Stage A candidates strictly using Stage A **development/validation metrics** before touching any locked test split:
  - **Overall manipulation (DGM4):** Compare `M1_reg_128_32_scaled` (best balanced accuracy `0.6989`, lowest pristine FP rate `22.40%`) vs `M1_ref_256_64_unscaled` (highest Macro F1 `0.6746`) vs `M2_decision_clip`.
  - **Image-text consistency (NewsCLIPpings):** Compare `C0_clip_cosine_dev_thresh` (best overall ROC-AUC `0.8745`, Macro F1 `0.8021`) vs `C2_mlp_128_scaled` (better `person_sbert` recall `60.00%`), or an out-of-fold calibrated combination of `[cos_sim, p_C2]` fit ONLY on `newsclippings_cal_v1.csv`.
  - **Synthetic image origin:** Retain frozen `UniversalFakeDetectHead` as a calibrated origin signal with explicit generator/compression caveats (or run the separately approved corrective CLIP head experiment first).

## 2. Independent Probability Calibration (Clean Disjoint Reserves Only)
- Fit **temperature scaling / Platt logistic calibration / isotonic checks** (evaluating ECE, Brier score, and reliability diagrams) **independently per task** on untouched clean calibration reserves:
  - DGM4 manipulation head -> fit ONLY on `data/manifests/dgm4_cal_clean_v1.csv` (`497` donor-disjoint samples).
  - NewsCLIPpings consistency head -> fit ONLY on `data/manifests/newsclippings_cal_v1.csv` (`347` group-disjoint samples).
  - UniversalFakeDetect -> evaluate calibration curve on an untouched GenImage dev/cal split **separate** from the inspected `2,396` set (do not equate threshold `0.10` with calibrated probability).

## 3. Decision Policy, Uncertainty Zones & `UNCERTAIN` Abstention Rules
- Define conservative two-threshold bands `[low_th, high_th]` per calibrated score using clean calibration curves so ambiguous / low-margin inputs map to **`UNCERTAIN`** instead of overconfident false flags:
  - Never conflate AI-generated disclosure (`synthetic_image` high + honest AI caption) with misinformation (`FAKE`).
  - Surface explicit specialist disagreements cleanly (e.g., high visual manipulation + low mismatch; low manipulation + low consistency; missing/corrupt input -> `UNCERTAIN`).
  - Attach plain-English, evidence-based explanations referencing ONLY observed specialist outputs and explicitly stating that factual truth is not externally verified.

## 4. Locked Test & External OOD Evaluation (Single-Pass Blind Run)
- Evaluate final frozen & calibrated pipeline **once** (no post-hoc tuning!) on:
  1. `dgm4_test_dgm4_v1.csv` (`2,246`) and strict `dgm4_test_donor_disjoint_v1.csv` (`2,229`).
  2. `newsclippings_test_v1.csv` (`497`).
  3. External OOD benchmark **VERITE** (`VERITE.zip`, Zenodo `10474450`, `1,001` real-world Snopes/Reuters out-of-context & verified examples — already verified zero caption overlap with NewsCLIPpings!).

## 5. Runtime, Resource & UI/API Readiness Validation
- Benchmark end-to-end single-sample and batched inference latency and peak RTX 4050 VRAM (`<= 2.0 GB` target) on all 6 heads + calibration/explanation layer, finalize schema & error-handling tests, and freeze Stage B before building any end-user web/UI layer.
