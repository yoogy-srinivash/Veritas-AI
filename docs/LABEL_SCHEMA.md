# Unified Dataset Manifest & Label Schema

## 1. Strict Task Separation

This project maintains six distinct target definitions. Missing or inapplicable annotations are represented explicitly as `"unknown"` and **never** coerced to `0` (negative).

| Field | Allowed Values | DGM4 Definition | GenImage Definition | VERITE Definition |
|---|---|---|---|---|
| `overall_manipulation_label` | `0`, `1`, `"unknown"` | `0` if `fake_cls == "orig"`, else `1` | `"unknown"` (full-image synthesis, not localized news manipulation) | `"unknown"` (real-world OOC/miscaptioned misinformation, not synthetic media manipulation) |
| `visual_manipulation_label` | `0`, `1`, `"unknown"` | `1` if `face_swap` or `face_attribute` present; `0` otherwise | `"unknown"` | `"unknown"` (verify if any edited images exist) |
| `textual_manipulation_label` | `0`, `1`, `"unknown"` | `1` if `text_swap` or `text_attribute` present; `0` otherwise | `"unknown"` (image-only) | `"unknown"` (misleading real text vs. synthetic token swap) |
| `image_origin_label` | `0`, `1`, `"unknown"` | `0` when `visual_manipulation_label == 0` (unedited VisualNews photo); `"unknown"` when face-edited (localized edit, not full-image synthesis) | `0` = real natural photo, `1` = AI-generated image | `"unknown"` (unless explicitly annotated) |
| `image_text_consistency_label` | `0`, `1`, `"unknown"` | `"unknown"` (DGM4 labels forgery mechanics, not verified contextual consistency) | `"unknown"` (image-only) | `0` = Truthful/consistent, `1` = Out-of-Context or Miscaptioned (mapped carefully per task) |
| `factual_credibility_label` | `0`, `1`, `"unknown"` | `"unknown"` | `"unknown"` | Derived strictly from Snopes/Reuters fact-check ground truth (evaluation only) |

## 2. DGM4 `fake_cls` Exact Mapping

Verified against `hsrr/DGM4/tools/multilabel_metrics.py`:

| `fake_cls` | `FS` | `FA` | `TS` | `TA` | `visual` | `textual` | `overall` | `image_origin` |
|---|---|---|---|---|---|---|---|---|
| `orig` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `face_swap` | 1 | 0 | 0 | 0 | 1 | 0 | 1 | `"unknown"` |
| `face_attribute` | 0 | 1 | 0 | 0 | 1 | 0 | 1 | `"unknown"` |
| `text_swap` | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 0 |
| `text_attribute` | 0 | 0 | 0 | 1 | 0 | 1 | 1 | 0 |
| `face_swap&text_swap` | 1 | 0 | 1 | 0 | 1 | 1 | 1 | `"unknown"` |
| `face_swap&text_attribute` | 1 | 0 | 0 | 1 | 1 | 1 | 1 | `"unknown"` |
| `face_attribute&text_swap` | 0 | 1 | 1 | 0 | 1 | 1 | 1 | `"unknown"` |
| `face_attribute&text_attribute` | 0 | 1 | 0 | 1 | 1 | 1 | 1 | `"unknown"` |

## 3. Unified Manifest Fields (`UnifiedManifestRecord`)

Implemented in `src/data/schema.py`:
- `sample_id`, `dataset_source`, `dataset_version`
- `image_path`, `caption`
- `original_image_id`, `original_caption_id`, `content_group_id`
- `image_origin_label`, `visual_manipulation_label`, `textual_manipulation_label`, `overall_manipulation_label`, `image_text_consistency_label`
- `manipulation_category`, `generator_name`
- `annotation_availability` (dict of booleans per task for masked supervision)
- `image_sha256`, `perceptual_hash`, `split` (`train` / `val` / `test` / `unassigned`)
