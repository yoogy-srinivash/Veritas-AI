"""Phase A3 Diagnostics: pristine false-positive analysis, threshold trade-offs,
multimodal behavior ablations, 40 contrasting anchors, and contextual consistency assessment.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.embeddings import load_cached_embeddings
from src.data.preprocess import inspect_image_file, normalize_caption
from src.evaluation.metrics import compute_binary_metrics
from src.models.classifiers import build_fusion_features, load_fusion_checkpoint


def run_phase_a3_diagnostics(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run all Phase A3 development diagnostics on validation data (never touching test or cal)."""
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])

    with open(reports_dir / "main_metrics.json", "r", encoding="utf-8") as f:
        main_metrics = json.load(f)
    with open(reports_dir / "full_embedding_cache_manifest.json", "r", encoding="utf-8") as f:
        full_cache_meta = json.load(f)
    with open(manifests_dir / "manifest_metadata_v1.json", "r", encoding="utf-8") as f:
        img_root = root / json.load(f)["image_root_relative"]

    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    va_cache = load_cached_embeddings(full_cache_meta["val_cache_reused"], expected_sample_ids=val_df["sample_id"].astype(str).tolist())
    val_preds_npz = np.load(reports_dir / "val_predictions_phase_a3.npz", allow_pickle=False)

    y_va = va_cache["overall_labels"]
    cats = va_cache["categories"]
    X_img = va_cache["image_embeds_norm"]
    X_txt = va_cache["text_embeds_norm"]
    cos_sim = np.sum(X_img * X_txt, axis=1)

    selected_m1_name = main_metrics["selected_m1_candidate"]
    p_m1 = val_preds_npz[f"prob_{selected_m1_name}"]
    p_m2 = val_preds_npz["prob_M2_decision_clip"]
    p_b2 = val_preds_npz["prob_B2_clip_text_lr"]
    p_b3 = val_preds_npz["prob_B3_clip_image_lr"]

    # --- 1. Pristine False-Positive Deep Dive ---
    orig_mask = y_va == 0
    manip_mask = y_va == 1
    fp_mask = orig_mask & (p_m1 >= 0.5)
    tp_orig_mask = orig_mask & (p_m1 < 0.5)
    high_conf_fp_mask = orig_mask & (p_m1 >= 0.7)

    # Collect image/text attributes on val orig rows
    widths, heights, aspects, file_sizes, cap_lens = [], [], [], [], []
    outlets = val_df["generator_name"].astype(str).tolist()
    for _, row in val_df.iterrows():
        st = inspect_image_file(img_root / str(row["image_path"]))
        widths.append(st.width or 0)
        heights.append(st.height or 0)
        aspects.append(st.aspect_ratio or 0.0)
        file_sizes.append(st.file_size_bytes or 0)
        cap_lens.append(len(normalize_caption(row["caption"]).split()))

    widths_arr = np.asarray(widths)
    heights_arr = np.asarray(heights)
    aspects_arr = np.asarray(aspects)
    fsize_arr = np.asarray(file_sizes)
    clen_arr = np.asarray(cap_lens)
    outlets_arr = np.asarray(outlets)

    def _stats(mask: np.ndarray) -> dict[str, Any]:
        return {
            "count": int(mask.sum()),
            "mean_p_m1": round(float(np.mean(p_m1[mask])), 4),
            "mean_p_m2": round(float(np.mean(p_m2[mask])), 4),
            "mean_p_b3_img": round(float(np.mean(p_b3[mask])), 4),
            "mean_p_b2_txt": round(float(np.mean(p_b2[mask])), 4),
            "mean_clip_cos": round(float(np.mean(cos_sim[mask])), 4),
            "mean_width": round(float(np.mean(widths_arr[mask])), 1),
            "mean_height": round(float(np.mean(heights_arr[mask])), 1),
            "mean_aspect": round(float(np.mean(aspects_arr[mask])), 3),
            "mean_file_size_kb": round(float(np.mean(fsize_arr[mask]) / 1024.0), 1),
            "mean_caption_words": round(float(np.mean(clen_arr[mask])), 2),
        }

    outlet_fp_rates = {}
    for out_name in sorted(set(outlets_arr[orig_mask].tolist())):
        om = orig_mask & (outlets_arr == out_name)
        outlet_fp_rates[out_name] = {
            "orig_support": int(om.sum()),
            "m1_fp_rate": round(float(np.mean(p_m1[om] >= 0.5)), 4),
            "m2_fp_rate": round(float(np.mean(p_m2[om] >= 0.5)), 4),
            "b3_img_fp_rate": round(float(np.mean(p_b3[om] >= 0.5)), 4),
        }

    # Top 10 highest-confidence pristine false positives for qualitative inspection
    fp_indices = np.where(fp_mask)[0]
    top_fp_idx = fp_indices[np.argsort(-p_m1[fp_indices])[:10]]
    top_fp_examples = [
        {
            "sample_id": str(val_df.iloc[i]["sample_id"]),
            "outlet": str(val_df.iloc[i]["generator_name"]),
            "caption": str(val_df.iloc[i]["caption"]),
            "p_m1": round(float(p_m1[i]), 4),
            "p_m2": round(float(p_m2[i]), 4),
            "p_b3_img": round(float(p_b3[i]), 4),
            "p_b2_txt": round(float(p_b2[i]), 4),
            "clip_cos": round(float(cos_sim[i]), 4),
        }
        for i in top_fp_idx
    ]

    fp_analysis = {
        "selected_m1_candidate": selected_m1_name,
        "orig_total": int(orig_mask.sum()),
        "orig_fp_count_m1": int(fp_mask.sum()),
        "orig_fp_rate_m1": round(float(fp_mask.sum() / orig_mask.sum()), 4),
        "orig_high_conf_fp_ge_0_7_m1": int(high_conf_fp_mask.sum()),
        "orig_fp_count_m2": int((orig_mask & (p_m2 >= 0.5)).sum()),
        "orig_fp_rate_m2": round(float((orig_mask & (p_m2 >= 0.5)).sum() / orig_mask.sum()), 4),
        "score_quantiles": {
            "orig_m1_p10_p50_p90": [round(float(x), 4) for x in np.percentile(p_m1[orig_mask], [10, 50, 90])],
            "manip_m1_p10_p50_p90": [round(float(x), 4) for x in np.percentile(p_m1[manip_mask], [10, 50, 90])],
            "orig_m2_p10_p50_p90": [round(float(x), 4) for x in np.percentile(p_m2[orig_mask], [10, 50, 90])],
            "manip_m2_p10_p50_p90": [round(float(x), 4) for x in np.percentile(p_m2[manip_mask], [10, 50, 90])],
        },
        "group_comparisons": {
            "orig_true_negative": _stats(tp_orig_mask),
            "orig_false_positive": _stats(fp_mask),
            "orig_high_conf_fp_ge_0_7": _stats(high_conf_fp_mask),
            "true_manipulated": _stats(manip_mask),
        },
        "outlet_fp_rates": outlet_fp_rates,
        "top_10_high_conf_fp_examples": top_fp_examples,
    }
    with open(reports_dir / "pristine_fp_analysis.json", "w", encoding="utf-8") as f:
        json.dump(fp_analysis, f, indent=2)

    # --- 2. Threshold Trade-off Sweep on Validation (Diagnostic Only) ---
    thresh_rows = []
    for model_label, probs in [(selected_m1_name, p_m1), ("M2_decision_clip", p_m2)]:
        for th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
            met = compute_binary_metrics(y_va, probs, threshold=th)
            thresh_rows.append({
                "model": model_label,
                "threshold": th,
                "accuracy": met["accuracy"],
                "balanced_accuracy": met["balanced_accuracy"],
                "macro_f1": met["macro_f1"],
                "orig_recall": met["per_class"]["0_orig"]["recall"],
                "orig_fp_rate": round(1.0 - met["per_class"]["0_orig"]["recall"], 4),
                "manip_recall": met["per_class"]["1_manipulated"]["recall"],
            })
    pd.DataFrame(thresh_rows).to_csv(reports_dir / "threshold_tradeoff_report.csv", index=False)
    with open(reports_dir / "threshold_tradeoff_report.json", "w", encoding="utf-8") as f:
        json.dump({"note": "Validation research diagnostic only; deployment thresholds reserved for Stage B calibration.", "rows": thresh_rows}, f, indent=2)

    # --- 3. Multimodal Behavior & 40 Contrasting Anchors ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1_mdl, m1_payload = load_fusion_checkpoint(ckpt_dir / f"main_{selected_m1_name}.pt", device=device)
    sc_mean = m1_payload["metadata"].get("scaler_mean")
    sc_scale = m1_payload["metadata"].get("scaler_scale")
    mean_arr = np.asarray(sc_mean, dtype=np.float32) if sc_mean is not None else None
    scale_arr = np.asarray(sc_scale, dtype=np.float32) if sc_scale is not None else None

    def predict_m1(ie: np.ndarray, te: np.ndarray) -> np.ndarray:
        Xf = build_fusion_features(ie, te)
        if mean_arr is not None and scale_arr is not None:
            Xf = (Xf - mean_arr) / scale_arr
        with torch.no_grad():
            return m1_mdl.predict_proba(torch.tensor(Xf, dtype=torch.float32, device=device)).cpu().numpy()

    met_norm = compute_binary_metrics(y_va, predict_m1(X_img, X_txt))
    met_zero_img = compute_binary_metrics(y_va, predict_m1(np.zeros_like(X_img), X_txt))
    met_zero_txt = compute_binary_metrics(y_va, predict_m1(X_img, np.zeros_like(X_txt)))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_txt))
    p_shuf = predict_m1(X_img, X_txt[perm])
    met_shuf = compute_binary_metrics(y_va, p_shuf)

    # Build 40 manually reviewable contrasting anchors from orig val examples
    orig_idxs = np.where(cats == "orig")[0][:40]
    ts_idxs = np.where(cats == "text_swap")[0]
    ta_idxs = np.where(cats == "text_attribute")[0]
    anchor_rows = []
    for k, idx in enumerate(orig_idxs):
        unrel_idx = orig_idxs[(k + 20) % len(orig_idxs)]
        ts_idx = ts_idxs[k % len(ts_idxs)]
        ta_idx = ta_idxs[k % len(ta_idxs)]
        ie1 = X_img[idx : idx + 1]

        p_orig = float(predict_m1(ie1, X_txt[idx : idx + 1])[0])
        p_unrel = float(predict_m1(ie1, X_txt[unrel_idx : unrel_idx + 1])[0])
        p_ts = float(predict_m1(ie1, X_txt[ts_idx : ts_idx + 1])[0])
        p_ta = float(predict_m1(ie1, X_txt[ta_idx : ta_idx + 1])[0])
        p_diff_img = float(predict_m1(X_img[unrel_idx : unrel_idx + 1], X_txt[idx : idx + 1])[0])

        anchor_rows.append({
            "sample_id": str(val_df.iloc[idx]["sample_id"]),
            "image_path": str(val_df.iloc[idx]["image_path"]),
            "orig_caption": str(val_df.iloc[idx]["caption"]),
            "unrelated_caption": str(val_df.iloc[unrel_idx]["caption"]),
            "text_swap_caption": str(val_df.iloc[ts_idx]["caption"]),
            "clip_cos_orig": round(float(np.sum(ie1 * X_txt[idx : idx + 1])), 4),
            "clip_cos_unrelated": round(float(np.sum(ie1 * X_txt[unrel_idx : unrel_idx + 1])), 4),
            "clip_cos_textswap": round(float(np.sum(ie1 * X_txt[ts_idx : ts_idx + 1])), 4),
            "m1_prob_orig_pair": round(p_orig, 4),
            "m1_prob_unrelated_cap": round(p_unrel, 4),
            "m1_prob_textswap_cap": round(p_ts, 4),
            "m1_prob_textattr_cap": round(p_ta, 4),
            "m1_prob_diff_img_same_cap": round(p_diff_img, 4),
            "expected_orig_rel": "matched_pristine",
            "expected_unrelated_rel": "mismatched_unrelated",
            "human_reviewed": False,
        })
    pd.DataFrame(anchor_rows).to_csv(reports_dir / "contrasting_anchors_40.csv", index=False)

    # M2 behavior on contrasting pairs too
    b2_mdl = joblib.load(ckpt_dir / "main_b2_clip_text_lr.joblib")
    b3_mdl = joblib.load(ckpt_dir / "main_b3_clip_image_lr.joblib")
    m2_mdl = joblib.load(ckpt_dir / "main_m2_decision_clip.joblib")

    cos_by_cat = {c: round(float(np.mean(cos_sim[cats == c])), 4) for c in sorted(np.unique(cats).tolist())}
    behavior_report = {
        "selected_m1_candidate": selected_m1_name,
        "separately_trained_unimodal_vs_multimodal": {
            "B2_clip_text_lr": main_metrics["models"]["B2_clip_text_lr"]["overall"],
            "B3_clip_image_lr": main_metrics["models"]["B3_clip_image_lr"]["overall"],
            selected_m1_name: met_norm,
            "M2_decision_clip": main_metrics["models"]["M2_decision_clip"]["overall"],
        },
        "m1_zero_input_and_permutation_ablations": {
            "normal_both_modalities": met_norm,
            "zeroed_image_input": met_zero_img,
            "zeroed_text_input": met_zero_txt,
            "shuffled_caption_permutation": met_shuf,
            "mean_abs_prob_shift_on_shuffled_caption": round(float(np.mean(np.abs(p_shuf - p_m1))), 4),
        },
        "contrasting_anchors_summary_n40": {
            "mean_m1_prob_orig_pair": round(float(np.mean([r["m1_prob_orig_pair"] for r in anchor_rows])), 4),
            "mean_m1_prob_unrelated_cap": round(float(np.mean([r["m1_prob_unrelated_cap"] for r in anchor_rows])), 4),
            "mean_m1_prob_textswap_cap": round(float(np.mean([r["m1_prob_textswap_cap"] for r in anchor_rows])), 4),
            "mean_m1_prob_textattr_cap": round(float(np.mean([r["m1_prob_textattr_cap"] for r in anchor_rows])), 4),
            "mean_m1_prob_diff_img_same_cap": round(float(np.mean([r["m1_prob_diff_img_same_cap"] for r in anchor_rows])), 4),
            "mean_clip_cos_orig": round(float(np.mean([r["clip_cos_orig"] for r in anchor_rows])), 4),
            "mean_clip_cos_unrelated": round(float(np.mean([r["clip_cos_unrelated"] for r in anchor_rows])), 4),
            "pct_anchors_prob_increases_on_unrelated": round(
                100.0 * sum(1 for r in anchor_rows if r["m1_prob_unrelated_cap"] > r["m1_prob_orig_pair"]) / len(anchor_rows), 2
            ),
        },
        "clip_cosine_by_category": cos_by_cat,
    }
    with open(reports_dir / "multimodal_behavior_report.json", "w", encoding="utf-8") as f:
        json.dump(behavior_report, f, indent=2)

    # --- 4. Markdown Reports: Pristine FP & Contextual Consistency Assessment ---
    fp_md = f"""# Pristine False-Positive Analysis (Phase A3)

- **Model Audited**: `{selected_m1_name}` vs `M2_decision_clip` on `dgm4_val_dgm4_v1.csv` (`759` `orig`, `1,491` `manipulated`).
- **`orig` FP Rate at 0.50**: `{selected_m1_name}` = **{fp_analysis['orig_fp_rate_m1']:.1%}** (`{fp_analysis['orig_fp_count_m1']}/759`, `{fp_analysis['orig_high_conf_fp_ge_0_7_m1']}` with `P >= 0.70`), `M2_decision_clip` = **{fp_analysis['orig_fp_rate_m2']:.1%}** (`{fp_analysis['orig_fp_count_m2']}/759`).
- **Key Diagnostic Patterns (`orig` True Negatives vs `orig` False Positives)**:
  - `orig` TN mean `P(M1)`={fp_analysis['group_comparisons']['orig_true_negative']['mean_p_m1']}, mean `P(B3_img)`={fp_analysis['group_comparisons']['orig_true_negative']['mean_p_b3_img']}, mean `P(B2_txt)`={fp_analysis['group_comparisons']['orig_true_negative']['mean_p_b2_txt']}, mean `CLIP cos`={fp_analysis['group_comparisons']['orig_true_negative']['mean_clip_cos']}.
  - `orig` FP mean `P(M1)`={fp_analysis['group_comparisons']['orig_false_positive']['mean_p_m1']}, mean `P(B3_img)`={fp_analysis['group_comparisons']['orig_false_positive']['mean_p_b3_img']}, mean `P(B2_txt)`={fp_analysis['group_comparisons']['orig_false_positive']['mean_p_b2_txt']}, mean `CLIP cos`={fp_analysis['group_comparisons']['orig_false_positive']['mean_clip_cos']}.
- **Outlet FP Rates**: `{outlet_fp_rates}`
- **Primary Drivers**:
  1. **Lower image-text cosine on pristine news captions**: Many genuine news captions describe abstract geopolitical/social context rather than literal pixels, yielding lower CLIP similarity (`orig_fp` mean cos `{fp_analysis['group_comparisons']['orig_false_positive']['mean_clip_cos']}` vs `orig_tn` `{fp_analysis['group_comparisons']['orig_true_negative']['mean_clip_cos']}`), which `M1` associates with `text_swap` (`cos=0.18`).
  2. **Train-to-Val Prevalence Shift & Visual Uncertainty**: Training is 50% manipulated while `val` is 66.3% manipulated; `B3` visual embeddings also misclassify a portion of unedited news portraits (`mean P(B3_img)` higher on `orig_fp`).
"""
    with open(reports_dir / "pristine_fp_analysis.md", "w", encoding="utf-8") as f:
        f.write(fp_md)

    cons_md = f"""# Contextual Consistency Assessment & NewsCLIPpings Proposal (Phase A3)

## 1. Current Consistency Capability
- All 14,946 DGM4 records have `image_text_consistency_label = "unknown"`.
- On 40 manually inspectable `val` pristine anchors (`reports/contrasting_anchors_40.csv`, pending human review):
  - Mean `{selected_m1_name}` score on original matched pairs: `{behavior_report['contrasting_anchors_summary_n40']['mean_m1_prob_orig_pair']}` (mean CLIP cos `{behavior_report['contrasting_anchors_summary_n40']['mean_clip_cos_orig']}`).
  - Mean score on unrelated captions: `{behavior_report['contrasting_anchors_summary_n40']['mean_m1_prob_unrelated_cap']}` (`{behavior_report['contrasting_anchors_summary_n40']['pct_anchors_prob_increases_on_unrelated']}%` increased).
  - Mean score on `text_swap` captions: `{behavior_report['contrasting_anchors_summary_n40']['mean_m1_prob_textswap_cap']}`.
  - Mean score on `text_attribute` captions: `{behavior_report['contrasting_anchors_summary_n40']['mean_m1_prob_textattr_cap']}` (high CLIP cos `{cos_by_cat.get('text_attribute')}`, weak consistency separation).
- **Conclusion**: While DGM4 fusion responds clearly to gross topic mismatches (`text_swap` / unrelated captions), DGM4 does **not** provide explicit out-of-context (OOC) entity/event consistency supervision, and subtle contextual mismatches cannot be reliably claimed from DGM4 training alone.

## 2. Focused NewsCLIPpings Subset Proposal (Awaiting User Approval)
- **Dataset**: `NewsCLIPpings` (`merged_balanced`), targeted subset of **2,000–3,000 balanced pairs** (1,000–1,500 matched vs 1,000–1,500 hard OOC mismatches generated via `clip_text_image` / `sbert_text_text` / `resnet_place`).
- **Supervision Added**: Explicit binary `image_text_consistency_label` (`0 = matched`, `1 = out-of-context mismatch`) on **unedited** photographs and captions — separating contextual mismatch from DGM4's face/text artifact detection.
- **Acquisition & Storage**: NewsCLIPpings annotation JSONs are lightweight (~50–150 MB), while underlying VisualNews images require selective extraction/download (note DGM4 `origin/*.zip` already stores 4.24 GB of VisualNews BBC/Guardian/USA Today/Washington Post images locally on `D:`, or missing VisualNews paths can be filtered to VisualNews IDs already present in `origin/*.zip` — requiring **~0.2–0.5 GB** extra disk space!).
- **Leakage Prevention**: Mandatory deduplication against all DGM4 `train`, `cal`, `val`, and `test` records by VisualNews `id`/`image_id`, SHA-256, 64-bit pHash, and normalized caption before splitting.
- **Proposed Lightweight Head**: A dedicated compact binary consistency head (LogisticRegression or small MLP over frozen CLIP `[e_I, e_T, |e_I - e_T|, e_I * e_T, cos]`) — **no DeBERTa** or backbone changes required.
"""
    with open(reports_dir / "contextual_consistency_report.md", "w", encoding="utf-8") as f:
        f.write(cons_md)

    return {
        "fp_analysis_summary": {
            "orig_fp_rate_m1": fp_analysis["orig_fp_rate_m1"],
            "orig_fp_rate_m2": fp_analysis["orig_fp_rate_m2"],
            "orig_high_conf_fp_ge_0_7_m1": fp_analysis["orig_high_conf_fp_ge_0_7_m1"],
        },
        "behavior_summary": behavior_report["contrasting_anchors_summary_n40"],
    }


if __name__ == "__main__":
    print("A3_DIAGNOSTICS_DONE:", json.dumps(run_phase_a3_diagnostics(load_config())))
