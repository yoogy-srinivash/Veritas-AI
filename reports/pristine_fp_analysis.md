# Pristine False-Positive Analysis (Phase A3)

- **Model Audited**: `M1_ref_256_64_unscaled` vs `M2_decision_clip` on `dgm4_val_dgm4_v1.csv` (`759` `orig`, `1,491` `manipulated`).
- **`orig` FP Rate at 0.50**: `M1_ref_256_64_unscaled` = **35.2%** (`267/759`, `125` with `P >= 0.70`), `M2_decision_clip` = **25.7%** (`195/759`).
- **Key Diagnostic Patterns (`orig` True Negatives vs `orig` False Positives)**:
  - `orig` TN mean `P(M1)`=0.2647, mean `P(B3_img)`=0.3549, mean `P(B2_txt)`=0.3986, mean `CLIP cos`=0.2859.
  - `orig` FP mean `P(M1)`=0.7055, mean `P(B3_img)`=0.5444, mean `P(B2_txt)`=0.5493, mean `CLIP cos`=0.2624.
- **Outlet FP Rates**: `{'real:bbc': {'orig_support': 148, 'm1_fp_rate': 0.2838, 'm2_fp_rate': 0.3378, 'b3_img_fp_rate': 0.3243}, 'real:guardian': {'orig_support': 403, 'm1_fp_rate': 0.3598, 'm2_fp_rate': 0.2605, 'b3_img_fp_rate': 0.2705}, 'real:usa_today': {'orig_support': 96, 'm1_fp_rate': 0.3542, 'm2_fp_rate': 0.1354, 'b3_img_fp_rate': 0.5417}, 'real:washington_post': {'orig_support': 112, 'm1_fp_rate': 0.4107, 'm2_fp_rate': 0.2411, 'b3_img_fp_rate': 0.4554}}`
- **Primary Drivers**:
  1. **Lower image-text cosine on pristine news captions**: Many genuine news captions describe abstract geopolitical/social context rather than literal pixels, yielding lower CLIP similarity (`orig_fp` mean cos `0.2624` vs `orig_tn` `0.2859`), which `M1` associates with `text_swap` (`cos=0.18`).
  2. **Train-to-Val Prevalence Shift & Visual Uncertainty**: Training is 50% manipulated while `val` is 66.3% manipulated; `B3` visual embeddings also misclassify a portion of unedited news portraits (`mean P(B3_img)` higher on `orig_fp`).
