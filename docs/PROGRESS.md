# Project Progress Log

## Stage A — Multimodal Content Verification System

### Phase A0 — Initialization and Feasibility
- **Status**: Approved & Completed (2026-11-25)

### Phase A1 — Local GPU Validation & Dataset Preparation
- **Status**: Conditionally Approved & Completed (2026-11-25)

### Phase A2 — Pilot Training
- **Status**: Conditionally Approved & Completed (2026-11-25)

### Phase A3 — Main Training and Multimodal Fusion
- **Status**: Approved & Completed (2026-11-25)
- **Date**: 2026-11-25
- **Summary**:
  - Built donor-safe `dgm4_eligible_train_v1.csv` (`9,779` records, `9,352` connected OOF groups) excluding all `125` eval-donor/target overlaps and all `pilot_cal_reserved_v1.csv` (`500` samples, `538` group rows, `520` ID/donor rows; `671` union excluded). Verified `0` overlap across eligible train, calibration, val, and test.
  - Audited the `17` shared `val<->test` donor face IDs (`17` val rows, `17` test rows) and defined dual reporting: primary `val_full` (`n=2,250`) and strict `val_donor_disjoint` (`n=2,233`), keeping `dgm4_test_dgm4_v1.csv` (`2,246`) and `pilot_cal_reserved_v1.csv` (`500`) locked.
  - Extracted and cached frozen FP16 CLIP ViT-L/14 (`clip_crop`) embeddings for all `9,779` eligible records (`2,497` reused from pilot + `7,282` newly extracted in `155.67 s`, `1,243.61 MB` peak reserved VRAM).
  - Trained and compared full-data unimodal baselines (`B1` TF-IDF+LR, `B2` CLIP Text LR, `B3` CLIP Image LR), auxiliary visual/textual heads, 5 focused `M1` feature-level fusion candidates (including 3-seed regularized runs), and 5-fold group-aware OOF `M2` decision-level fusion (`M2_decision_clip`, `M2_decision_clip_tfidf`).
  - Best `M1` on validation Macro F1: `M1_ref_256_64_unscaled` (Acc `0.6964`, Bal Acc `0.6846`, Macro F1 `0.6746`, ROC-AUC `0.7560`, PR-AUC `0.8664`, `orig` recall `0.6482`, `manip` recall `0.7210`); best `M1` on ROC-AUC/Bal Acc/`orig` recall: `M1_single_128_scaled` / `M1_reg_128_32_scaled` (ROC-AUC `0.7579`, PR-AUC `0.8720`, Bal Acc `0.6989`, `orig` recall `0.7760`). `M2_decision_clip`: Acc `0.6556`, Bal Acc `0.6770`, Macro F1 `0.6472`, ROC-AUC `0.7455`, `orig` recall `0.7431`.
  - Executed learning curves (`2,500 -> 5,000 -> 9,779`), pristine FP analysis, diagnostic threshold sweep, zero-input/permutation ablations, 40-anchor contrasting evaluation, and contextual consistency assessment (NewsCLIPpings 2k–3k proposal documented, not downloaded).
  - All `29/29` automated pytest tests passed. Manual inspection of `reports/sample_visualization.html` and `reports/contrasting_anchors_40.csv` remains unconfirmed.

### Phase A4 — Synthetic-Image Detection
- **Status**: Approved & Completed (2026-11-25)
- **Date**: 2026-11-25
- **Summary**:
  - Froze Phase A3 DGM4 candidates (`M1_ref_256_64_unscaled`, `M1_reg_128_32_scaled`, `M1_single_128_scaled`, `M2_decision_clip`) plus baselines and auxiliary heads with SHA-256 checksums in `checkpoints/frozen_stage_a_dgm4_candidates.json`.
  - Excluded the 3 pilot-donor-overlapping rows (`dgm4_train_574732_face_swap`, `dgm4_train_1216330_face_swap&text_swap`, `dgm4_train_206961_face_swap`) from calibration to create `data/manifests/dgm4_cal_clean_v1.csv` (`497` samples: `250` pristine / `247` manipulated; zero overlap with pilot, eligible train, val, and test).
  - Created metadata-only strict donor-disjoint test protocol manifest `data/manifests/dgm4_test_donor_disjoint_v1.csv` (`2,229` samples: `747` pristine / `1,482` manipulated; excluding `17` shared val-test donor rows) alongside unaltered `dgm4_test_dgm4_v1.csv` (`2,246` samples), with `0` test predictions inspected.
  - Selectively streamed and deduplicated `2,396` GenImage images (`1,200` real JPEG / `1,196` synthetic PNG across 8 generators: `ADM`, `BigGAN`, `Midjourney`, `VQDM`, `glide`, `stable_diffusion_v_1_4`, `stable_diffusion_v_1_5`, `wukong`) from pinned `nebula/GenImage-arrow@3f4b9f921a67`, preserving `29.73 GiB` free on `D:`. Audited severe format asymmetry (`100%` JPEG natural vs `100%` PNG synthetic) and native generator resolution differences.
  - Evaluated frozen pretrained UniversalFakeDetect (`CenterCrop(224)` + raw unnormalized CLIP ViT-L/14 features + `ufd_fc_weights.pth`): raw ROC-AUC `0.8745` (`95% CI [0.8607, 0.8874]`), PR-AUC `0.8806`, Acc@0.5 `0.6891` (real recall `97.92%`, fake recall `39.80%`); on JPEG QF=96 unbiased-aligned alignment: ROC-AUC `0.8405`, Acc@0.5 `0.6306`; evaluated `256-600 px` size-matched control (raw AUC `0.8877`, QF96 AUC `0.8458`), 8 per-generator metrics, disjoint threshold split sensitivity (`t=0.10` from dev half), 9 perturbation robustness conditions, and qualitative failure cases.
  - Implemented unified `StageAVerificationPipeline` (`src/inference/stage_a_pipeline.py`) enforcing separate UFD vs DGM4 transforms/features and strict caption invariance for `synthetic_image_prob_raw`, and documented `docs/NEWSCLIPPINGS_FEASIBILITY_PLAN.md` (no download/training).

### Phase A5 — Consistency Extension & Stage A Audit
- **Status**: Approved & Completed (2026-11-25)
- **Date**: 2026-11-25
- **Summary**:
  - Verified preserved Phase A3/A4 checkpoint/manifest checksums and kept locked DGM4 tests & `497`-sample calibration reserve untouched. Documented UFD limitations and a deferred corrective training proposal in `docs/SYNTHETIC_DETECTOR_IMPROVEMENT_PROPOSAL.md`.
  - Acquired **`2,759`** balanced, leakage-free NewsCLIPpings pairs (`train=1,469`, `val=446`, `cal=347`, `test=497` locked for Stage B; `2,135` unique images, `1,389` unique captions) across all 4 official retrieval methods (`person_sbert_text_text`, `scene_resnet_place`, `semantics_clip_text_image`, `semantics_clip_text_text`) by reusing local `DGM4/origin/*.zip` archives (`0` external VisualNews image downloads, `31.67 GB` free on `D:`). Reported exact `merged_balanced`-only shortfall (`1,066` DGM4-disjoint pairs) and audited **`0`** DGM4 overlap, **`0`** VERITE overlap, and **`0`** cross-partition violations.
  - Validated CLIP preprocessing (`0` bad images, `0` truncated captions `>77` tokens), extracted FP16 CLIP ViT-L/14 embeddings for `train` and `val`, and trained consistency baselines: unimodal controls stayed at chance (`Uni_image_only_lr` AUC `0.4968`, `Uni_text_only_lr` AUC `0.5001`), while **`C0_clip_cosine_dev_thresh`** achieved Acc `0.8027`, Macro F1 `0.8021`, ROC-AUC `0.8745`, PR-AUC `0.8904`, and `89.19%` same-caption pairwise ranking accuracy; **`C2_mlp_128_scaled`** achieved Acc `0.7870`, Macro F1 `0.7864`, ROC-AUC `0.8435` while doubling `person_sbert` hard mismatch recall (`60.00%` vs `30.00%`). Both significantly outperformed cross-task `Diagnostic_DGM4_M1_reg_cross_task` (`0.7469` AUC).
  - Generated 7 development-only complementarity/failure showcase cases (`reports/stage_a_failure_cases.json`, human review `PENDING`), extended `StageAInferenceOutput` & `StageAVerificationPipeline` to expose all 6 independent raw scores + `model_status` with strict missing-input/missing-model handling, and completed `docs/STAGE_A_AUDIT.md` and `docs/STAGE_B_EXECUTION_PLAN.md`.

### Phase A6 — Model Performance Optimization
- **Status**: Completed (awaiting user approval for Stage B)
- **Date**: 2026-11-25
- **Summary**:
  - Preserved all Stage A frozen checkpoints/manifests verbatim and generated `checkpoints/frozen_phase_a6_candidates.json` (`20` versioned Phase A6 checkpoints). Kept all final test sets, calibration reserves, and `VERITE` untouched.
  - Expanded local DGM4 training pool from `9,779` -> **`28,408`** (`20,000` nested slice, `27,515` OOF groups, `14,958` orig / `13,450` manipulated across all 8 categories; `0` overlap with DGM4 `val`/`cal`/`test`, NewsCLIPpings `train`/`val`/`cal`/`test`, or `VERITE` captions). Retraining CLIP baselines lifted `v2_M1_single_128_scaled` ROC-AUC `0.7579 -> 0.7905` and `v2_aux_visual_lr` `0.7785 -> 0.7973`.
  - Evaluated `pad_square` `4x4` CLIP vision patch representations + BBox-MIL (`dev_n=9,779`): improved off-center visual recall (`60.82% -> 65.50%`) but did not surpass global `clip_crop` ROC-AUC (`0.7639` vs `0.7780`), so simpler global visual features were retained.
  - Evaluated `microsoft/deberta-v3-base` (`754 img/s` frozen extraction, `1,105 MB` VRAM): frozen MLP lifted textual manipulation ROC-AUC `0.7006 -> 0.7755`, and top-2-layer fine-tuning with aligned `fake_text_pos` token supervision achieved **`0.8401` ROC-AUC** (`2,380 MB` VRAM).
  - Improved fusion on `28,408` CLIP+DeBERTa: `A6_M1_mlp_256_64_clip_deberta` reached **`0.7407` Bal Acc**, **`0.6980` Macro F1**, **`0.7982` ROC-AUC**, **`85.77%` pristine specificity** (`14.23%` FP rate vs Stage A `35.18%`); 5-fold group OOF `A6_M2_meta_mlp16_clip_deberta_oof` (`113` params) reached **`0.7987` ROC-AUC**.
  - Reviewed NewsCLIPpings consistency: verified `97.75%` tie rate (`0.5068` rank acc) on identical captions for `Uni_text_only_lr` and retained both `C0_clip_cosine_dev_thresh` (`0.8745` AUC) and `C2_mlp_128_scaled` (`0.8435` AUC).
  - Executed separate GenImage v2 synthetic-image experiment (`6,920` images from `data/train` shards, `0` overlap with `genimage_eval_v1`; `26.97 GB` free on `D:`): `A6_Syn_MLP_128_NormCLIP` trained on raw + multi-QF/resized seen generators (`ADM`, `BigGAN`, `VQDM`, `SD v1.4`) lifted bias-aligned `JPEG QF=96` performance across **4 unseen generators** (`Midjourney`, `glide`, `wukong`, `SD v1.5`) from `56.92%` (`0.7897` AUC, Frozen UFD) to **`89.90%` balanced accuracy / `0.9704` ROC-AUC** (`94.04%` / `0.9872` raw).
  - Extended `StageAVerificationPipeline` (`preset="stage_a" | "phase_a6"`), generated dev showcase (`reports/a6_dev_failure_examples.json`, review `PENDING`), updated `docs/ARCHITECTURE.md` & `PHASE_A6_OPTIMIZATION_REPORT.md`, and verified all automated tests pass.

### Phase A7 — HAMMER Integration & Final Architecture Simplification
- **Status**: Completed (awaiting user review before Stage B)
- **Date**: 2026-11-25
- **Summary**:
  - Corrected Phase A6 evaluation inconsistencies in `reports/a7_evaluation_corrections.json`: verified `0` SHA-256 and `0` ID overlap between `genimage_a6_val_unseen_v2.csv` (`1,040`) and locked `genimage_a6_test_unseen_v2.csv` (`1,040`), clarified Stage A `M1_ref_256_64_unscaled` vs `M1_reg_128_32_scaled` baselines, and documented `A6_Syn_MLP_128_NormCLIP` Gaussian blur (`blur1`: `27.50%` unseen / `36.72%` seen natural specificity) and `resize224` (`69.81%` unseen) degradation.
  - Cloned official `rshaojimmy/MultiModal-DeepFake` (`third_party/MultiModal-DeepFake`, commit `33fc04f3a1f550f923848737c864eea32556f699`, `S-Lab License 1.0`) and acquired official `HAMMER_checkpoint_best.pth` (`3,725,369,148` bytes, SHA-256 `edb26f1ea2787119089437c21ac912706f4a59bfcd530ec7af1e06e40ae5d85e`, `891` state_dict keys including `itm_head`, `cls_head`, `bbox_head`, `it_cross_attn`, `aggregator`).
  - Verified DGM4 training-data overlap: `dgm4_val_dgm4_v1.csv` (`2,250`) and `dgm4_test_dgm4_v1.csv` (`2,246`) have `0` overlap with HAMMER's official `metadata/train.json`, whereas `dgm4_cal_clean_v1.csv` (`497`) overlaps `497/497` with `train.json` (so Stage B must carve a HAMMER-disjoint calibration split from `metadata/val.json` / `dgm4_val_dgm4_v1.csv`).
  - Implemented `src/models/hammer_adapter.py` (`HAMMERAdapter`) with `transformers 4.57.6` compatibility shims (no edits to upstream `third_party/`), benchmarked RTX 4050 FP32 (`174.25 ms`, `1,831.59 MB` VRAM) vs FP16 (`142.65 ms`, `2,288.56 MB` VRAM, `max_abs_diff <= 1.67e-07`), and evaluated on `dgm4_val_dgm4_v1.csv` (`2,250`): **ROC-AUC `0.9299`**, **Acc `0.8596`**, **Bal Acc `0.8238`**, **Macro F1 `0.8362`**, **Manip Recall `0.9336`**, **Pristine Recall `0.7141`**.
  - Simplified `StageAVerificationPipeline(preset="phase_a7")` (`343.69 ms`, `3,112.31 MB` peak VRAM) to load ONLY HAMMER + shared CLIP ViT-L/14 + `A6_Syn_MLP_128_NormCLIP` + `C0_cosine_lr`, preserving `verdict=None`, `calibrated_confidence=None`, `explanation=None` until Stage B, and updated `docs/ARCHITECTURE.md` and `PHASE_A7_HAMMER_INTEGRATION_REPORT.md`.

## Stage B — Calibration, Unified Verification & Final Evaluation

### Stage B — Calibration, Engine, Robustness & Locked Test Evaluation
- **Status**: Completed (2026-11-25)
- **Summary**:
  - Carved HAMMER-disjoint calibration (`dgm4_hammer_cal_v1.csv`, `400` rows) and dev (`dgm4_hammer_dev_v1.csv`, `1,850` rows) partitions from `dgm4_val_dgm4_v1.csv` (`0` overlap with HAMMER `train.json` or DGM4 test sets).
  - Fitted probability calibration (`checkpoints/stage_b_calibration.json`, `reports/stage_b_calibration_report.json`): HAMMER temperature scaling (`T=5.2603`, ECE `0.1379 -> 0.0620`), `A6_Syn_MLP_128_NormCLIP` Platt scaling (`genimage_a6_cal_v2.csv`, `n=360`), `C0_cosine_lr` Platt scaling (`newsclippings_cal_v1.csv`, `n=347`), and dev threshold sweep (`hammer_manip_threshold=0.74`).
  - Implemented `VerificationEngine` (`src/stage_b/verification_engine.py`), backend-ready `verify()` contract (`src/stage_b/inference_contract.py`), and froze configuration (`checkpoints/stage_b_frozen_config.json`).
  - Evaluated robustness (`reports/stage_b_robustness_report.json`, `n=30`), HAMMER modality ablation (`reports/stage_b_modality_ablation.json`, `n=100`), `15` difficult cases (`reports/stage_b_difficult_cases.json`), and audited `VERITE.zip` (`reports/stage_b_verite_report.json`, `NOT_RUN` due to empty `VERITE/images/` in archive).
  - Evaluated frozen engine once on locked test sets:
    - **DGM4 Donor-Disjoint (`n=2,229`)**: Selective (`11.98%` abstain, `n=1,962` accepted) Acc `0.9001`, Bal Acc `0.8691`, Macro F1 `0.8787`, ROC-AUC `0.9378` (full-set `0.9256`), `IoU@50 = 0.9204`, `IoU@75 = 0.7667`, token word-F1 `0.6177`.
    - **DGM4 Original Test (`n=2,246`)**: Selective (`11.98%` abstain, `n=1,977` accepted) Acc `0.9009`, Bal Acc `0.8694`, Macro F1 `0.8791`, ROC-AUC `0.9378` (full-set `0.9255`).
    - **NewsCLIPpings Test (`n=497`, consistency only)**: Acc `0.7706`, Bal Acc `0.7708`, Macro F1 `0.7689`, ROC-AUC `0.8588`.
    - **GenImage Test (`A6_Syn` only)**: Seen (`n=366`) Acc `0.9727`, ROC-AUC `0.9929`; Unseen (`n=1,040`) Acc `0.9365`, ROC-AUC `0.9812`.
  - Documented full results in `STAGE_B_FINAL_VERIFICATION_REPORT.md` (human review items marked `PENDING`).
