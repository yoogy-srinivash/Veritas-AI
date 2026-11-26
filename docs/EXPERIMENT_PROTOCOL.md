# Experiment & Evaluation Protocol (Stage A)

## 1. Progressive Training Stages (Local-First Workflow)

All stages execute primarily locally inside `D:\VeritasAI\.venv` on the RTX 4050 (6 GB VRAM) with model/embedding caches stored on `D:`, while Google Colab-compatible notebooks are maintained as a reproducible fallback.

1. **Smoke Test (Phase A2)**: 100–300 real DGM4 samples verifying data loading, preprocessing, CLIP embedding extraction, pairing alignment, GPU compatibility, checkpoint round-trip, and intentional small-batch overfitting.
2. **Pilot Training (Phase A2)**: 2,000–3,000 samples from frozen development splits comparing CLIP Text-Only, CLIP Image-Only, TF-IDF + LR, and initial Feature-Level Fusion. Inspect actual prediction errors, modality dominance, and shortcut behavior before scaling.
3. **Main Training (Phase A3)**: 10,000–15,000 usable DGM4 samples comparing Feature-Level Fusion and Decision-Level Fusion (trained strictly on group-aware out-of-fold unimodal predictions) against unimodal baselines on identical held-out samples.
4. **Synthetic-Image Evaluation (Phase A4)**: Evaluate pretrained UniversalFakeDetect without retraining on 2,000–3,000 balanced GenImage samples across multiple generators and controlled JPEG/resolution perturbations.

## 2. Splitting, Leakage Prevention & Imbalance Protocol

- **Leakage Prevention First**: Compute SHA-256, perceptual hash, VisualNews `original_image_id` / `original_caption_id`, and normalized caption hashes **before** balancing or feature extraction. Build connected `content_group_id` clusters and enforce zero group overlap across `train`, `val`, and `test`.
- **Official Splits vs. Subsampling**: Preserve official DGM4 `train`/`val`/`test` boundaries where feasible; if subsampling to a 10k–15k pool, sample at the `content_group_id` level using stratified group-aware sampling (~70% train / ~15% val / ~15% test).
- **Imbalance Handling**: Balance the training pool thoughtfully across `orig` and manipulation subtypes (`face_swap`, `face_attribute`, `text_swap`, `text_attribute`, combined) while keeping validation and test distributions uninflated and duplicate-free. Compute any class weights strictly from `train` labels. Never apply SMOTE or oversample before splitting.

## 3. Preprocessing & Alignment Safeguards

- Preserve raw images unaltered. Validate EXIF orientation, RGB conversion, alpha compositing, dimensions, and decoding errors.
- Measure CLIP token lengths (`max_length = 77`) and truncation percentages per manipulation category before training.
- Version embedding caches by `(manifest_version, model_id, preprocess_config_hash)` and assert strict `sample_id` ordering alignment across image embeddings, text embeddings, and labels.

## 4. Mandatory Evaluation Metrics & Sanity Checks

### Reported Metrics (All Models on Identical Test Samples)
- Accuracy, Balanced Accuracy, Macro F1, Precision, Recall
- Per-class Precision, Recall, F1, Support, and Confusion Matrix
- ROC-AUC and PR-AUC
- Per-manipulation-category and per-generator breakdown
- Training and inference wall-clock durations + dataset/split/checkpoint provenance

### Mandatory Sanity Checks
1. Majority-class baseline
2. Random-label negative control on held-out data
3. Small-batch overfitting test
4. Zero group-overlap leakage assertions
5. Metadata-only shortcut classifier (image format, dimensions, file size, caption length, source/generator cues)
6. Meaningful caption-swapping and image-swapping sensitivity checks on reviewed examples
7. Missing-modality handling and checkpoint reload determinism

### Aspirational Research Targets (Not Guaranteed)
- DGM4 in-domain accuracy $\ge 85\%$ and Macro F1 $\ge 0.80$, with multimodal fusion outperforming the strongest unimodal baseline.
- Test set remains locked until architecture/hyperparameter selection on `val` is finalized. VERITE remains strictly untouched during Stage A tuning.
