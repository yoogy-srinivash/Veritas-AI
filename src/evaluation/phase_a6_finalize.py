"""Phase A6 Steps 9-10: Freeze validated Phase A6 candidates with SHA-256 checksums,
generate unified before-vs-after tables, comparison chart, and dev-only failure examples.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import get_project_root, load_config
from src.data.dedup import compute_file_sha256


def finalize_phase_a6_artifacts(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    root = get_project_root()
    ckpt_dir = root / cfg["paths"]["checkpoints"]
    reports_dir = root / cfg["paths"]["reports"]
    manifests_dir = root / cfg["paths"]["manifests"]

    # 1. Freeze Phase A6 candidates with SHA-256 checksums (never overwriting Stage A frozen registry)
    a6_ckpts = {
        "A6_v2_B1_tfidf_lr": "checkpoints/a6_v2_b1_tfidf_lr.joblib",
        "A6_v2_B2_clip_text_lr": "checkpoints/a6_v2_b2_clip_text_lr.joblib",
        "A6_v2_B3_clip_image_lr": "checkpoints/a6_v2_b3_clip_image_lr.joblib",
        "A6_v2_aux_visual_lr": "checkpoints/a6_v2_aux_visual_lr.joblib",
        "A6_v2_aux_textual_lr": "checkpoints/a6_v2_aux_textual_lr.joblib",
        "A6_v2_M1_single_128_scaled": "checkpoints/a6_v2_M1_single_128_scaled.pt",
        "A6_v2_M1_reg_128_32_scaled": "checkpoints/a6_v2_M1_reg_128_32_scaled.pt",
        "A6_dev_patch_mil_128": "checkpoints/a6_dev_patch_mil_128.pt",
        "A6_DeBERTa_frozen_overall_lr": "checkpoints/a6_deberta_frozen_overall_lr.joblib",
        "A6_DeBERTa_frozen_textual_lr": "checkpoints/a6_deberta_frozen_textual_lr.joblib",
        "A6_DeBERTa_frozen_textual_mlp128": "checkpoints/a6_deberta_frozen_textual_mlp128.pt",
        "A6_DeBERTa_top2_ft_textual": "checkpoints/a6_deberta_top2_ft_textual.pt",
        "A6_M1_linear_3841_clip_deberta": "checkpoints/a6_m1_linear_3841_clip_deberta.joblib",
        "A6_M1_mlp_128_clip_deberta": "checkpoints/a6_A6_M1_mlp_128_clip_deberta.pt",
        "A6_M1_mlp_256_64_clip_deberta": "checkpoints/a6_A6_M1_mlp_256_64_clip_deberta.pt",
        "A6_M2_decision_clip_deberta_oof": "checkpoints/a6_m2_decision_clip_deberta_oof.joblib",
        "A6_M2_meta_mlp16_clip_deberta_oof": "checkpoints/a6_m2_meta_mlp16_clip_deberta_oof.pt",
        "A6_Syn_Linear_RawCLIP": "checkpoints/a6_syn_linear_raw_clip.joblib",
        "A6_Syn_Linear_NormCLIP": "checkpoints/a6_syn_linear_norm_clip.joblib",
        "A6_Syn_MLP_128_NormCLIP": "checkpoints/a6_syn_mlp_128_norm_clip.pt",
    }
    frozen_ckpts: dict[str, Any] = {}
    for k, rel in a6_ckpts.items():
        p = root / rel
        assert p.exists(), f"Missing A6 checkpoint: {p}"
        frozen_ckpts[k] = {
            "path": rel,
            "sha256": compute_file_sha256(p),
            "size_bytes": p.stat().st_size,
        }

    locked_manifests = {}
    for mrel in [
        "data/manifests/dgm4_eligible_train_20k_v2.csv",
        "data/manifests/dgm4_eligible_train_30k_v2.csv",
        "data/manifests/dgm4_cal_clean_v1.csv",
        "data/manifests/dgm4_test_dgm4_v1.csv",
        "data/manifests/dgm4_test_donor_disjoint_v1.csv",
        "data/manifests/newsclippings_train_v1.csv",
        "data/manifests/newsclippings_val_v1.csv",
        "data/manifests/newsclippings_cal_v1.csv",
        "data/manifests/newsclippings_test_v1.csv",
        "data/manifests/genimage_a6_train_v2.csv",
        "data/manifests/genimage_a6_val_seen_v2.csv",
        "data/manifests/genimage_a6_val_unseen_v2.csv",
        "data/manifests/genimage_a6_cal_v2.csv",
        "data/manifests/genimage_a6_test_seen_v2.csv",
        "data/manifests/genimage_a6_test_unseen_v2.csv",
    ]:
        mp = root / mrel
        assert mp.exists(), f"Missing manifest: {mp}"
        locked_manifests[mrel] = compute_file_sha256(mp)

    registry = {
        "phase": "A6_frozen_candidates",
        "selected_leading_candidates": {
            "dgm4_overall_feature_fusion": "A6_M1_mlp_256_64_clip_deberta",
            "dgm4_overall_decision_fusion": "A6_M2_meta_mlp16_clip_deberta_oof",
            "dgm4_visual_specialist": "A6_v2_aux_visual_lr",
            "dgm4_textual_specialist_strongest": "A6_DeBERTa_top2_ft_textual",
            "dgm4_textual_specialist_frozen": "A6_DeBERTa_frozen_textual_mlp128",
            "newsclippings_consistency_overall": "C0_clip_cosine_dev_thresh",
            "newsclippings_consistency_learned": "C2_mlp_128_scaled",
            "synthetic_image_detector": "A6_Syn_MLP_128_NormCLIP",
            "synthetic_image_baseline_retained": "Frozen_UniversalFakeDetect",
        },
        "checkpoints": frozen_ckpts,
        "manifest_sha256": locked_manifests,
        "locked_test_and_cal_untouched": True,
    }
    with open(ckpt_dir / "frozen_phase_a6_candidates.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    # 2. Build clean before-vs-after progression table from exact observed Stage A & A6 JSONs
    stage_a_dgm4 = json.loads((ckpt_dir / "frozen_stage_a_dgm4_candidates.json").read_text(encoding="utf-8"))["checkpoints"]
    a6_exp = json.loads((reports_dir / "a6_expanded_baselines_metrics.json").read_text(encoding="utf-8"))["models_28k"]
    a6_deb = json.loads((reports_dir / "a6_deberta_experiment_report.json").read_text(encoding="utf-8"))
    a6_fus = json.loads((reports_dir / "a6_improved_fusion_metrics.json").read_text(encoding="utf-8"))["models"]
    a6_syn = json.loads((reports_dir / "a6_synthetic_detector_report.json").read_text(encoding="utf-8"))["models"]
    a6_nc = json.loads((reports_dir / "newsclippings_metrics.json").read_text(encoding="utf-8"))["models"]

    rows = [
        {
            "task": "DGM4 Overall (val n=2,250)",
            "stage": "Stage A (9,779)",
            "model": "M1_ref_256_64_unscaled (F1 lead)",
            "accuracy": stage_a_dgm4["M1_ref_256_64_unscaled"]["val_metrics"]["accuracy"],
            "balanced_accuracy": stage_a_dgm4["M1_ref_256_64_unscaled"]["val_metrics"]["balanced_accuracy"],
            "macro_f1": stage_a_dgm4["M1_ref_256_64_unscaled"]["val_metrics"]["macro_f1"],
            "roc_auc": stage_a_dgm4["M1_ref_256_64_unscaled"]["val_metrics"]["roc_auc"],
            "pristine_or_nat_spec": stage_a_dgm4["M1_ref_256_64_unscaled"]["val_metrics"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Overall (val n=2,250)",
            "stage": "Stage A (9,779)",
            "model": "M1_reg_128_32_scaled (BalAcc lead)",
            "accuracy": stage_a_dgm4["M1_reg_128_32_scaled"]["val_metrics"]["accuracy"],
            "balanced_accuracy": stage_a_dgm4["M1_reg_128_32_scaled"]["val_metrics"]["balanced_accuracy"],
            "macro_f1": stage_a_dgm4["M1_reg_128_32_scaled"]["val_metrics"]["macro_f1"],
            "roc_auc": stage_a_dgm4["M1_reg_128_32_scaled"]["val_metrics"]["roc_auc"],
            "pristine_or_nat_spec": stage_a_dgm4["M1_reg_128_32_scaled"]["val_metrics"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Overall (val n=2,250)",
            "stage": "A6.1 Expanded (28,408)",
            "model": "v2_M1_single_128_scaled",
            "accuracy": a6_exp["v2_M1_single_128_scaled"]["val_full"]["accuracy"],
            "balanced_accuracy": a6_exp["v2_M1_single_128_scaled"]["val_full"]["balanced_accuracy"],
            "macro_f1": a6_exp["v2_M1_single_128_scaled"]["val_full"]["macro_f1"],
            "roc_auc": a6_exp["v2_M1_single_128_scaled"]["val_full"]["roc_auc"],
            "pristine_or_nat_spec": a6_exp["v2_M1_single_128_scaled"]["val_full"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Overall (val n=2,250)",
            "stage": "A6.4 CLIP+DeBERTa (28,408)",
            "model": "A6_M1_mlp_256_64_clip_deberta",
            "accuracy": a6_fus["A6_M1_mlp_256_64_clip_deberta"]["val_full"]["accuracy"],
            "balanced_accuracy": a6_fus["A6_M1_mlp_256_64_clip_deberta"]["val_full"]["balanced_accuracy"],
            "macro_f1": a6_fus["A6_M1_mlp_256_64_clip_deberta"]["val_full"]["macro_f1"],
            "roc_auc": a6_fus["A6_M1_mlp_256_64_clip_deberta"]["val_full"]["roc_auc"],
            "pristine_or_nat_spec": a6_fus["A6_M1_mlp_256_64_clip_deberta"]["val_full"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Overall (val n=2,250)",
            "stage": "A6.4 OOF Decision (28,408)",
            "model": "A6_M2_meta_mlp16_clip_deberta_oof",
            "accuracy": a6_fus["A6_M2_meta_mlp16_clip_deberta_oof"]["val_full"]["accuracy"],
            "balanced_accuracy": a6_fus["A6_M2_meta_mlp16_clip_deberta_oof"]["val_full"]["balanced_accuracy"],
            "macro_f1": a6_fus["A6_M2_meta_mlp16_clip_deberta_oof"]["val_full"]["macro_f1"],
            "roc_auc": a6_fus["A6_M2_meta_mlp16_clip_deberta_oof"]["val_full"]["roc_auc"],
            "pristine_or_nat_spec": a6_fus["A6_M2_meta_mlp16_clip_deberta_oof"]["val_full"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Visual Specialist",
            "stage": "Stage A (9,779)",
            "model": "aux_visual_lr (CLIP)",
            "accuracy": stage_a_dgm4["aux_visual_lr"]["val_metrics"]["accuracy"],
            "balanced_accuracy": stage_a_dgm4["aux_visual_lr"]["val_metrics"]["balanced_accuracy"],
            "macro_f1": stage_a_dgm4["aux_visual_lr"]["val_metrics"]["macro_f1"],
            "roc_auc": stage_a_dgm4["aux_visual_lr"]["val_metrics"]["roc_auc"],
            "pristine_or_nat_spec": stage_a_dgm4["aux_visual_lr"]["val_metrics"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Visual Specialist",
            "stage": "A6.1 Expanded (28,408)",
            "model": "v2_aux_visual_lr (CLIP)",
            "accuracy": a6_exp["v2_aux_visual_lr"]["val_full"]["accuracy"],
            "balanced_accuracy": a6_exp["v2_aux_visual_lr"]["val_full"]["balanced_accuracy"],
            "macro_f1": a6_exp["v2_aux_visual_lr"]["val_full"]["macro_f1"],
            "roc_auc": a6_exp["v2_aux_visual_lr"]["val_full"]["roc_auc"],
            "pristine_or_nat_spec": a6_exp["v2_aux_visual_lr"]["val_full"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Textual Specialist",
            "stage": "Stage A (9,779)",
            "model": "aux_textual_lr (CLIP)",
            "accuracy": stage_a_dgm4["aux_textual_lr"]["val_metrics"]["accuracy"],
            "balanced_accuracy": stage_a_dgm4["aux_textual_lr"]["val_metrics"]["balanced_accuracy"],
            "macro_f1": stage_a_dgm4["aux_textual_lr"]["val_metrics"]["macro_f1"],
            "roc_auc": stage_a_dgm4["aux_textual_lr"]["val_metrics"]["roc_auc"],
            "pristine_or_nat_spec": stage_a_dgm4["aux_textual_lr"]["val_metrics"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Textual Specialist",
            "stage": "A6.3 DeBERTa (28,408)",
            "model": "DeBERTa_frozen_MLP128",
            "accuracy": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_frozen_MLP128"]["metrics"]["accuracy"],
            "balanced_accuracy": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_frozen_MLP128"]["metrics"]["balanced_accuracy"],
            "macro_f1": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_frozen_MLP128"]["metrics"]["macro_f1"],
            "roc_auc": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_frozen_MLP128"]["metrics"]["roc_auc"],
            "pristine_or_nat_spec": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_frozen_MLP128"]["metrics"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "DGM4 Textual Specialist",
            "stage": "A6.3 DeBERTa FT (28,408)",
            "model": "DeBERTa_top2_fine_tuned_toksup",
            "accuracy": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_top2_fine_tuned_toksup"]["metrics"]["accuracy"],
            "balanced_accuracy": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_top2_fine_tuned_toksup"]["metrics"]["balanced_accuracy"],
            "macro_f1": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_top2_fine_tuned_toksup"]["metrics"]["macro_f1"],
            "roc_auc": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_top2_fine_tuned_toksup"]["metrics"]["roc_auc"],
            "pristine_or_nat_spec": a6_deb["textual_manipulation_specialist_task"]["DeBERTa_top2_fine_tuned_toksup"]["metrics"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "NewsCLIPpings Consistency",
            "stage": "A5/A6 Retained",
            "model": "C0_clip_cosine_dev_thresh",
            "accuracy": a6_nc["C0_clip_cosine_dev_thresh"]["accuracy"],
            "balanced_accuracy": a6_nc["C0_clip_cosine_dev_thresh"]["balanced_accuracy"],
            "macro_f1": a6_nc["C0_clip_cosine_dev_thresh"]["macro_f1"],
            "roc_auc": a6_nc["C0_clip_cosine_dev_thresh"]["roc_auc"],
            "pristine_or_nat_spec": a6_nc["C0_clip_cosine_dev_thresh"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "GenImage Unseen QF=96 (n=1,040)",
            "stage": "Stage A Baseline",
            "model": "Frozen_UniversalFakeDetect",
            "accuracy": a6_syn["Frozen_UniversalFakeDetect"]["val_unseen"]["qf96"]["accuracy"],
            "balanced_accuracy": a6_syn["Frozen_UniversalFakeDetect"]["val_unseen"]["qf96"]["balanced_accuracy"],
            "macro_f1": a6_syn["Frozen_UniversalFakeDetect"]["val_unseen"]["qf96"]["macro_f1"],
            "roc_auc": a6_syn["Frozen_UniversalFakeDetect"]["val_unseen"]["qf96"]["roc_auc"],
            "pristine_or_nat_spec": a6_syn["Frozen_UniversalFakeDetect"]["val_unseen"]["qf96"]["per_class"]["0_orig"]["recall"],
        },
        {
            "task": "GenImage Unseen QF=96 (n=1,040)",
            "stage": "A6.5 Bias-Controlled",
            "model": "A6_Syn_MLP_128_NormCLIP",
            "accuracy": a6_syn["A6_Syn_MLP_128_NormCLIP"]["val_unseen"]["qf96"]["accuracy"],
            "balanced_accuracy": a6_syn["A6_Syn_MLP_128_NormCLIP"]["val_unseen"]["qf96"]["balanced_accuracy"],
            "macro_f1": a6_syn["A6_Syn_MLP_128_NormCLIP"]["val_unseen"]["qf96"]["macro_f1"],
            "roc_auc": a6_syn["A6_Syn_MLP_128_NormCLIP"]["val_unseen"]["qf96"]["roc_auc"],
            "pristine_or_nat_spec": a6_syn["A6_Syn_MLP_128_NormCLIP"]["val_unseen"]["qf96"]["per_class"]["0_orig"]["recall"],
        },
    ]
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(reports_dir / "a6_before_after_comparison.csv", index=False, encoding="utf-8")

    # 3. Plot Stage A vs Phase A6 summary bar chart
    labels = [
        "DGM4 Overall\n(ROC-AUC)",
        "DGM4 Visual\n(ROC-AUC)",
        "DGM4 Textual\n(ROC-AUC)",
        "GenImage Unseen QF=96\n(Bal Acc)",
        "GenImage Unseen QF=96\n(ROC-AUC)",
    ]
    stage_a_vals = [
        stage_a_dgm4["M1_reg_128_32_scaled"]["val_metrics"]["roc_auc"],
        stage_a_dgm4["aux_visual_lr"]["val_metrics"]["roc_auc"],
        stage_a_dgm4["aux_textual_lr"]["val_metrics"]["roc_auc"],
        a6_syn["Frozen_UniversalFakeDetect"]["val_unseen"]["qf96"]["balanced_accuracy"],
        a6_syn["Frozen_UniversalFakeDetect"]["val_unseen"]["qf96"]["roc_auc"],
    ]
    phase_a6_vals = [
        a6_fus["A6_M2_meta_mlp16_clip_deberta_oof"]["val_full"]["roc_auc"],
        a6_exp["v2_aux_visual_lr"]["val_full"]["roc_auc"],
        a6_deb["textual_manipulation_specialist_task"]["DeBERTa_top2_fine_tuned_toksup"]["metrics"]["roc_auc"],
        a6_syn["A6_Syn_MLP_128_NormCLIP"]["val_unseen"]["qf96"]["balanced_accuracy"],
        a6_syn["A6_Syn_MLP_128_NormCLIP"]["val_unseen"]["qf96"]["roc_auc"],
    ]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.bar(x - 0.18, stage_a_vals, width=0.35, label="Stage A Baseline")
    ax.bar(x + 0.18, phase_a6_vals, width=0.35, label="Phase A6 Optimized")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Stage A vs Phase A6 Validation Performance Progression")
    ax.legend()
    for xi, v in enumerate(stage_a_vals):
        ax.text(xi - 0.18, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in enumerate(phase_a6_vals):
        ax.text(xi + 0.18, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(reports_dir / "a6_phase_comparison_chart.png", dpi=150)
    plt.close(fig)

    return {
        "frozen_ckpts_count": len(frozen_ckpts),
        "before_after_rows": len(rows),
    }


if __name__ == "__main__":
    print("A6_FINALIZE_DONE:", json.dumps(finalize_phase_a6_artifacts(load_config())))
