# Multimodal Content Verification System — Architecture

## 1. Phase A7 Simplified Active Architecture

The active verification pipeline (`StageAVerificationPipeline(preset="phase_a7")`) accepts **two input modalities** (an RGB image and an accompanying caption/claim) and uses three cleanly separated components:

1. **Multimodal Manipulation Detection & Grounding — Official Pretrained HAMMER (Third-Party)**
   - **Source**: `rshaojimmy/MultiModal-DeepFake` (`third_party/MultiModal-DeepFake`, commit `33fc04f3a1f550f923848737c864eea32556f699`, `S-Lab License 1.0` non-commercial research).
   - **Internal Architecture**:
     - Vision encoder: ViT-B/16 (`256x256` bicubic resize, 768-d hidden width).
     - Text encoder: BERT (`bert-base-uncased` with `configs/config_bert.json`, trailing `[SEP]` stripped at inference).
     - Cross-modal fusion: Hierarchical multimodal cross-attention (`it_cross_attn`) + `aggregator` token.
     - Four heads (`is_train=False`):
       - `itm_head`: Binary manipulation logit (`P(manipulated) = softmax[:, 1]`).
       - `cls_head`: 4-way multi-label logits (`face_swap`, `face_attribute`, `text_swap`, `text_attribute` via `sigmoid`).
       - `bbox_head`: Manipulated image region `[cx, cy, w, h]` converted to original pixel `xyxy`.
       - Token classifier (`logits_tok`): Word-aligned manipulated text token probabilities.
   - **Adapter**: `src/models/hammer_adapter.py` (`HAMMERAdapter`), inference-only without ground-truth labels, boxes, or token positions.

2. **AI-Generated Image Detection — `A6_Syn_MLP_128_NormCLIP` (Project-Trained)**
   - **Backbone**: Shared frozen `openai/clip-vit-large-patch14` (`FrozenCLIPBackbone`), CenterCrop(224) preprocessing, L2-normalized 768-d image embedding.
   - **Head**: `checkpoints/a6_syn_mlp_128_norm_clip.pt` (2-layer MLP with StandardScaler, trained on bias-controlled GenImage v2).
   - **Known Limitation**: Natural-image specificity degrades sharply under Gaussian blur (`blur1`: 27.50% unseen, 36.72% seen) and heavy downscaling (`resize224`: 69.81% unseen); retained subject to Stage B reliability validation.

3. **Contextual Image-Text Consistency — `C0_cosine_lr` (Project-Trained)**
   - **Backbone**: Reuses the **same** frozen `openai/clip-vit-large-patch14` instance (`clip_crop` preprocessing).
   - **Head**: `checkpoints/nc_c0_cosine_lr.joblib` (logistic regression on `-clip_cosine_similarity`).

## 2. Component Attribution & Archival Separation

- **Third-Party Pretrained**: HAMMER (`HAMMER_checkpoint_best.pth`, `ViT-B/16 + BERT + cross-attention`), `CLIP ViT-L/14` (`openai/clip-vit-large-patch14`).
- **Project-Trained Active Heads**: `A6_Syn_MLP_128_NormCLIP`, `C0_cosine_lr`.
- **Archived Phase A0–A6 Research Artifacts** (preserved untouched in `checkpoints/` and `reports/`, not loaded in `preset="phase_a7"`): Stage A DGM4 `M1_*` / `M2_*`, `A6_M1` / `A6_M2` CLIP+DeBERTa fusion models, `DeBERTa` textual heads, `Frozen_UniversalFakeDetect`, and `C1`/`C2` NewsCLIPpings models.
- **Stage B / C Deferred**: `verdict`, `calibrated_confidence`, and `explanation` remain `None` in Stage A.

## 4. Stage B — Calibration, Unified Verification Engine & Inference Contract

Stage B wraps the frozen `phase_a7` pipeline in `src/stage_b/verification_engine.py` (`VerificationEngine`) and exposes a backend-ready API in `src/stage_b/inference_contract.py` (`VerificationRequest`, `VerificationResponse`, `verify()`):

1. **Leakage-Safe Calibration (`src/stage_b/create_cal_partition.py`, `src/stage_b/calibrate.py`)**:
   - **HAMMER**: Temperature scaling ($T = 5.2603$) fitted on `data/manifests/dgm4_hammer_cal_v1.csv` (`400` group-disjoint samples carved from `dgm4_val_dgm4_v1.csv`, `0` overlap with HAMMER `train.json` or DGM4 test sets).
   - **A6_Syn_MLP_128_NormCLIP**: Platt scaling (`a = 9.4839`, `b = -5.9610`) fitted on `data/manifests/genimage_a6_cal_v2.csv` (`360` samples).
   - **C0_cosine_lr**: Platt scaling (`a = 15.5138`, `b = -7.5981`) fitted on `data/manifests/newsclippings_cal_v1.csv` (`347` samples).
   - **Threshold Selection**: Dev balanced-accuracy sweep (`500` samples from `dgm4_hammer_dev_v1.csv`) selected `hammer_manip_threshold = 0.74`.

2. **Three-Way Verdict & Abstention Policy (`checkpoints/stage_b_frozen_config.json`)**:
   - **`REAL`**: Calibrated manipulation probability `< 0.30`. Synthetic origin alone (`A6_Syn`) or contextual mismatch alone (`C0_cosine`) does not produce a `FAKE` verdict; instead, those signals are surfaced in `explanation` and `uncertainty_reasons`.
   - **`FAKE`**: Calibrated manipulation probability `>= 0.74` AND at least one secondary corroborating signal (manipulation type `>= 0.6`, positive-area `bbox_evidence`, high-confidence `token_evidence`, or `consistency_score >= 0.55`), outside the borderline guard.
   - **`UNCERTAIN`**: Missing image/model, probability in `[0.30, 0.74)`, borderline guard `[0.74, 0.82)` when both `syn_prob < 0.15` and `cons_score < 0.5`, or `>= 0.74` without any corroborating secondary signal.

3. **Deterministic Explanations**:
   - Template-based explanations (no LLM) citing calibrated/raw manipulation probabilities, dominant manipulation type, pixel bounding box coordinates, high-confidence altered tokens, and synthetic/consistency caveats.
