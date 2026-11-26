# Phase A2 Sanity & Consistency Diagnostic Report

## 1. Modality Sensitivity on M1 Fusion (Validation Split)
- **Both Modalities**: Macro F1 = `0.6392`, Acc = `0.6804`, ROC-AUC = `0.7165`
- **Zeroed Image Input**: Macro F1 = `0.4016`, Acc = `0.6609`, ROC-AUC = `0.5261`
- **Zeroed Text Input**: Macro F1 = `0.5385`, Acc = `0.6791`, ROC-AUC = `0.6809`
- **Shuffled Caption Control**: Macro F1 = `0.4764`, Mean |Δprob| = `0.2538`

## 2. CLIP Cosine Similarity Baseline Across DGM4 Categories
- `face_attribute`: mean cosine = `0.2734`
- `face_attribute&text_attribute`: mean cosine = `0.2404`
- `face_attribute&text_swap`: mean cosine = `0.1868`
- `face_swap`: mean cosine = `0.2675`
- `face_swap&text_attribute`: mean cosine = `0.2485`
- `face_swap&text_swap`: mean cosine = `0.179`
- `orig`: mean cosine = `0.2776`
- `text_attribute`: mean cosine = `0.2607`
- `text_swap`: mean cosine = `0.18`

## 3. Contrasting Pair Sensitivity (12 Pristine Anchors)
- Mean M1 P(manipulated) on original pair: `0.3432` (CLIP cos `0.2851`)
- Mean M1 P(manipulated) same image + unrelated caption: `0.6663` (CLIP cos `0.0841`)
- Mean M1 P(manipulated) same image + text_swap caption: `0.8141`
- Mean M1 P(manipulated) different image + same caption: `0.6663`
