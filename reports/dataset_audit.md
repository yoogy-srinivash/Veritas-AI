# Phase A1 Dataset Audit Report (DGM4)

- **Dataset**: `rshaojimmy/DGM4` (pinned commit `9efd3f1ca14cb1dac1692cdce0beea6844b968a6`)
- **Manifest Version**: `dgm4_v1`
- **Total Usable Samples**: `14946` (`train`: 10450, `val`: 2250, `test`: 2246)
- **Full Remote Dataset Size**: 281,015 raw entries across 10.73 GB

## 1. Leakage & Duplicate Prevention
- **Unique Content Groups**: 14414
- **Exact SHA-256 Duplicate Clusters**: 181
- **Near-Duplicate pHash Candidate Pairs (<=4 bits)**: 328
- **Removed Eval-Protected Records**: test-for-val=4, train-for-eval=50
- **Post-Cleanup Cross-Split Leakage**: `leakage_free = True` (violations = 0)

## 2. Image Preprocessing & Crop Coverage
- **Corrupted / Missing Images**: 0
- **CLIP `CenterCrop(224)` BBox Retention (visual manipulations)**: mean=0.847, <50% retained=13.05%, 0% retained=5.42%

## 3. Text Preprocessing & CLIP Token Truncation
- **Empty Captions**: 0
- **Exceeding 77 Tokens**: 0 / 14946 (0.0%)

## 4. Metadata Shortcut Diagnostic (Validation Split)
- **Overall Manipulation**: Majority Acc=0.3373 vs Metadata LogReg AUC=0.4953 vs Metadata HistGB AUC=0.541
- **Visual Manipulation**: Majority Acc=0.4604 vs Metadata LogReg AUC=0.5352 vs Metadata HistGB AUC=0.5531

## 5. Representative Visualization
- Rendered 45 examples across all 9 categories into `reports/sample_visualization.html`.
- Automated flags count: 6.
