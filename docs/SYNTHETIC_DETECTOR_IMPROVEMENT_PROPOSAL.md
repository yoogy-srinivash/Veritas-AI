# Synthetic-Image Detector Improvement Proposal (Deferred — Requires User Approval)

**Status:** Proposed research experiment only (NOT executed in Phase A5).

## 1. Motivation & Observed UniversalFakeDetect Limitations

Evaluated on our deduplicated `2,396`-image GenImage subset (`1,200` real / `1,196` synthetic across 8 generators):
- **Threshold & Recall Failure:** At the official threshold `0.50`, frozen pretrained UniversalFakeDetect (`ufd_fc_weights.pth` on raw 768-d CLIP `ViT-L/14` features) achieved `68.91%` accuracy (`0.8745` ROC-AUC), `97.92%` real recall, and only **`39.80%` synthetic recall** (`720` synthetic false negatives, including **`21.33%` recall on Midjourney** and **`10.00%` on ADM**). Selecting `t=0.10` on a disjoint dev half lifted held-out balanced accuracy from `67.41%` to `75.36%`, still leaving synthetic recall at only `58.97%` (and threshold tuning does not produce calibrated probabilities).
- **Sensitivity to Compression & Resizing:** Aligning all images to `JPEG QF=96` reduced ROC-AUC from `0.8745` to `0.8405` and synthetic recall to `27.26%`; `QF=50` dropped ROC-AUC to `0.7398`, `Gaussian blur sigma=2` dropped it to `0.7076`, and `resize_224_square` dropped it to `0.7920`.
- **Previously Inspected Data Rule:** The existing `2,396`-image GenImage collection has already been inspected and **must not** be reused as a blind evaluation benchmark for any newly trained head.

## 2. Proposed Corrective Experiment Design

1. **Architecture Constraint (Zero Heavy Backbones):** Train a lightweight regularized classifier (L2 Logistic Regression and/or single-hidden-layer MLP `(128,)` with dropout + weight decay) directly on frozen CLIP `ViT-L/14` 768-d embeddings (comparing raw unnormalized vs L2-normalized features cleanly under fixed `CenterCrop(224)` vs `clip_crop` preprocessing ablations).
2. **Fresh Separate Training & Untouched Blind Evaluation Sets:**
   - Stream a **non-overlapping GenImage training split** (`data/train/<generator>/` from `nebula/GenImage-arrow`, ~`6,000–8,000` balanced images across seen training generators) plus a separate untouched **fresh GenImage blind test split** from `data/test/<generator>/` disjoint by filename/SHA-256/pHash from BOTH the old `2,396` subset and all new training data.
3. **Generator-Aware & Unseen-Generator Splitting:**
   - Reserve **2+ generators completely unseen during training** (e.g., train on `SD v1.4`, `VQDM`, `GLIDE`, `BigGAN`; evaluate seen vs unseen generalization on held-out `Midjourney`, `ADM`, `wukong`, `SD v1.5`, and ideally modern post-2023 diffusion/flow models if acquired under storage/license limits).
4. **Comparable Semantic Categories & Format/Size/Compression Bias Mitigation:**
   - Match ImageNet semantic class IDs (`n0...` synsets / caption tags) across real vs synthetic pairs so real photos and generated images share identical object distributions.
   - Standardize **both** real and synthetic training/evaluation images via randomized post-hoc JPEG recompression (`QF in {75, 85, 96}` during training augmentation, fixed `QF=96` + resolution-matched `256–600 px` bands during unbiased evaluation) so the classifier cannot shortcut on `PNG` vs `JPEG` containers or native `128x128`/`1024x1024` dimensions.
5. **Fair Benchmark vs Frozen UniversalFakeDetect:**
   - Compare the newly trained lightweight head head-to-head against frozen pretrained UniversalFakeDetect on the untouched unseen-generator and JPEG/size-aligned blind evaluation split, plus perturbation curves (`QF 90/70/50`, resize, blur).
