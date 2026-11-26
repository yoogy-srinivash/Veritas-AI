# Contextual Consistency Assessment & NewsCLIPpings Proposal (Phase A3)

## 1. Current Consistency Capability
- All 14,946 DGM4 records have `image_text_consistency_label = "unknown"`.
- On 40 manually inspectable `val` pristine anchors (`reports/contrasting_anchors_40.csv`, pending human review):
  - Mean `M1_ref_256_64_unscaled` score on original matched pairs: `0.3952` (mean CLIP cos `0.2815`).
  - Mean score on unrelated captions: `0.9301` (`95.0%` increased).
  - Mean score on `text_swap` captions: `0.9288`.
  - Mean score on `text_attribute` captions: `0.9476` (high CLIP cos `0.2607`, weak consistency separation).
- **Conclusion**: While DGM4 fusion responds clearly to gross topic mismatches (`text_swap` / unrelated captions), DGM4 does **not** provide explicit out-of-context (OOC) entity/event consistency supervision, and subtle contextual mismatches cannot be reliably claimed from DGM4 training alone.

## 2. Focused NewsCLIPpings Subset Proposal (Awaiting User Approval)
- **Dataset**: `NewsCLIPpings` (`merged_balanced`), targeted subset of **2,000–3,000 balanced pairs** (1,000–1,500 matched vs 1,000–1,500 hard OOC mismatches generated via `clip_text_image` / `sbert_text_text` / `resnet_place`).
- **Supervision Added**: Explicit binary `image_text_consistency_label` (`0 = matched`, `1 = out-of-context mismatch`) on **unedited** photographs and captions — separating contextual mismatch from DGM4's face/text artifact detection.
- **Acquisition & Storage**: NewsCLIPpings annotation JSONs are lightweight (~50–150 MB), while underlying VisualNews images require selective extraction/download (note DGM4 `origin/*.zip` already stores 4.24 GB of VisualNews BBC/Guardian/USA Today/Washington Post images locally on `D:`, or missing VisualNews paths can be filtered to VisualNews IDs already present in `origin/*.zip` — requiring **~0.2–0.5 GB** extra disk space!).
- **Leakage Prevention**: Mandatory deduplication against all DGM4 `train`, `cal`, `val`, and `test` records by VisualNews `id`/`image_id`, SHA-256, 64-bit pHash, and normalized caption before splitting.
- **Proposed Lightweight Head**: A dedicated compact binary consistency head (LogisticRegression or small MLP over frozen CLIP `[e_I, e_T, |e_I - e_T|, e_I * e_T, cos]`) — **no DeBERTa** or backbone changes required.
