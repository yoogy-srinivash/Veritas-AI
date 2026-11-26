# Dataset Feasibility & Quality Audit (Phase A0)

## 1. Project Isolation Verification

- **Workspace**: `d:\VeritasAI` was verified empty (`[]`) at project initialization.
- **Isolation**: Zero prior Veritas AI files, Fakeddit artifacts, checkpoints, or configs were accessed or imported.

## 2. Dataset Availability, Licensing & Storage Audit

| Dataset | Official Source | Access / Auth | License | Full Size | Feasibility for Project |
|---|---|---|---|---|---|
| **DGM4** | `github.com/hsrr/DGM4` & HF `rshaojimmy/DGM4` | Public, ungated | Apache-2.0 | **10.73 GB** (13 files: metadata JSONs 197.6 MB, origin zips 4.24 GB, manipulation zips 6.28 GB) | **Feasible (High)**. Metadata JSONs (`train.json` 144.9 MB, `val.json` 16.0 MB, `test.json` 36.8 MB) can be inspected before selective zip extraction / 10k–15k subsetting on Colab or `D:` (48.9 GB free). |
| **GenImage** (+ Unbiased GenImage) | `github.com/GenImage-Dataset/GenImage`, `unbiased-genimage.org`, HF `nebula/GenImage-arrow` | Public, ungated (full dataset also on GDrive/Baidu/Dataverse) | Research / dataset-specific (check per-generator licenses in `GenImage-arrow`) | **~500 GB** original / **654.98 GB** (`GenImage-arrow`) / **8.36 GB** (`Tiny-GenImage`) | **Full download infeasible locally**; **2,000–3,000 subset feasible** via HF streaming (`nebula/GenImage-arrow` per-generator `test` splits) + `UnbiasedGenImage` JPEG QF/resolution bias controls. |
| **VERITE** | `zenodo.org/records/10474450` | Open access | CC-BY-4.0 | **0.11 MB** (`VERITE.zip` contains URLs + captions + labels) | **Feasible with URL-rot risk**. Contains 1,000 pairs (338 Truthful, 338 Miscaptioned, 324 Out-of-Context) from Snopes/Reuters. Some source image URLs may be dead and must be audited in Stage B. Reserved strictly for independent evaluation. |
| **NewsCLIPpings** (Optional) | `github.com/g-luo/news_clippings` + VisualNews | Public repo; requires VisualNews images | Academic research | Multi-GB (VisualNews) | **Deferred**. Shares underlying VisualNews corpus with DGM4; introduce only if DGM4 consistency supervision proves insufficient, with strict VisualNews ID + perceptual hash deduplication. |

## 3. Pretrained Model Availability & Compatibility

- **CLIP ViT-L/14 (`openai/clip-vit-large-patch14`)**: Public, ungated on Hugging Face (`model.safetensors`, `config.json`, `preprocessor_config.json`, `tokenizer_config.json` verified accessible).
- **UniversalFakeDetect (`WisconsinAIVision/UniversalFakeDetect`)**: MIT license; `pretrained_weights/fc_weights.pth` verified accessible (4,083 bytes, `weight` `(1, 768)`, `bias` `(1,)`). Uses **unnormalized** `CLIP ViT-L/14` image features (`validate.py` uses `CenterCrop(224)` + CLIP mean/std; compatibility between `transformers` `CLIPModel.get_image_features` and OpenAI `clip.load("ViT-L/14")` must be numerically cross-checked in Phase A4).

## 4. Annotation Semantics & Pitfalls Identified

1. **DGM4 Manipulation Categories** (verified in `hsrr/DGM4/tools/multilabel_metrics.py`):
   - 9 exact `fake_cls` values: `orig`, `face_swap`, `face_attribute`, `text_swap`, `text_attribute`, and 4 combinations (`face_swap&text_swap`, `face_swap&text_attribute`, `face_attribute&text_swap`, `face_attribute&text_attribute`).
   - **230k vs. 281,015 Discrepancy**: The CVPR 2023 paper and GitHub README report ~230,000 samples (77,426 pristine + 152,574 manipulated). The pinned Hugging Face TPAMI-extension release (`rshaojimmy/DGM4@9efd3f1ca14cb1dac1692cdce0beea6844b968a6`) contains **281,015** records (`train: 208,184`, `val: 22,126`, `test: 50,705`; `128,441` pristine total), with zero missing paths/captions and zero annotation contradictions.
   - **Critical distinction**: `text_swap` and `text_attribute` use **unedited** `origin/` photographs (`visual_manipulation = 0`). `face_swap` and `face_attribute` use **unedited** captions (`textual_manipulation = 0`). `text_attribute` (B-GST sentiment/style edits) often keeps the same topic/entities, so textual manipulation does **not** automatically imply image-text mismatch.
2. **UniversalFakeDetect Sub-224px Handling**:
   - DGM4 subset minimum image dimensions are `207x193`. Verified on `torchvision==0.21.0` that UFD's official `transforms.CenterCrop(224)` symmetrically zero-pads images smaller than `224px` before `ToTensor()` and CLIP normalization (preserving original pixel scale without bicubic resampling).
3. **Donor-ID Cross-Split Dependencies in `dgm4_v1`**:
   - Face-swap filenames (`<target_id>-<donor_id>-simswap.jpg` / `-infoswap.jpg`) encode both the target image ID and donor face ID. While `dgm4_v1` has **0** cross-split `content_group_id`, `original_image_id`, `image_sha256`, `perceptual_hash`, or normalized caption overlaps, auditing donor IDs reveals residual cross-split identity reuse: `5` `train` target IDs appear as `val` donors (`59` shared donor IDs `train<->val`), `3` `train` donors / `5` `train` targets overlap `test` (`50` shared donor IDs `train<->test`), and `17` donor IDs overlap `val<->test`. Absolute absence of subtle identity overlap beyond implemented hash/ID checks is therefore **not** claimed; Phase A2 pilot sampling excludes `train` records with any donor/target ID overlap against `val`/`test`.
4. **VERITE vs. DGM4 Semantic Gap**:
   - DGM4 detects **synthetic face/text edits** on VisualNews human-centric news.
   - VERITE tests **real-world out-of-context and miscaptioned claims** (unmanipulated photos paired with misleading real-world context). High DGM4 accuracy does **not** imply VERITE generalization.

## 5. Shortcut Learning, Bias & Leakage Risks

- **DGM4 Folder/Filename Shortcuts**: Manipulated images live in `DGM4/manipulation/<method>/<id>-<method>.jpg` while originals live in `DGM4/origin/<outlet>/...`. File paths and IDs must never reach model inputs.
- **Compression / Resolution Shortcuts**: `origin/` VisualNews JPEGs vs. GAN/diffusion face-edited outputs (SimSwap, InfoSwap, HFGI, StyleCLIP) and GenImage generators vs. ImageNet real photos often differ systematically in JPEG quality factor (QF), file size, PNG vs. JPEG format, and image dimensions (`Fake or JPEG?`, `unbiased-genimage.org`). Metadata-only diagnostic classifiers must be run before main training.
- **Crop Loss Risk**: CLIP's `CenterCrop(224)` can crop out off-center manipulated faces (`fake_image_box`) or text context; bounding boxes must be inspected during Phase A1 preprocessing validation.
- **Content Grouping & Leakage**: DGM4 derives multiple manipulated variants from the same VisualNews `id` (e.g., `683133-013337-simswap.jpg`). Samples sharing VisualNews `id`, SHA-256, perceptual hash, or near-duplicate captions must be grouped into the same `content_group_id` before splitting.

## 6. Why Previous Fakeddit Implementations Failed (Mistakes Avoided)

1. **Noisy/ambiguous weak labels**: Fakeddit Reddit subreddit labels conflate satire, memes, photoshop jokes, and misinformation; DGM4 + GenImage + VERITE separate manipulation, synthetic origin, and contextual misinformation cleanly.
2. **Small unvalidated subsets without leakage/shortcut checks**: ~5,000 samples without perceptual deduplication or metadata-shortcut checks allow models to memorize Reddit formatting, aspect ratios, or source artifacts.
3. **Unimodal / caption shortcuts**: Models learned clickbait phrasing or image compression rather than cross-modal grounding.
4. **No calibration or `UNCERTAIN` state**: Binary forced decisions without OOD/insufficient-evidence abstention fail catastrophically on real-world inputs.

## 7. Hardware & Storage Constraints (Verified Local Audit)

- **Local Machine**: Windows 11, AMD Ryzen 9 7940HS, 16.0 GB system RAM, 16 CPU threads, `C:` 16.80 GB free, `D:` 48.92 GB free.
- **Local GPU Status**: NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM, Driver 555.97, CUDA 12.5) enabled and configured in an isolated project virtual environment (`D:\VeritasAI\.venv`) with CUDA-enabled PyTorch.
- **Operational Workflow**: Primary execution (dataset preparation, CLIP embedding extraction, unimodal/fusion training, UniversalFakeDetect evaluation, calibration, and Stage C app integration) runs **locally on `D:`** using RTX 4050 FP16 inference and configurable batch sizes. Google Colab notebooks are retained for reproducibility and fallback.
