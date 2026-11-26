"""Evaluation metrics, per-category breakdowns, and subgroup diagnostics for Stage A."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute complete binary classification metrics without hiding minority-class behavior."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_macro": round(float(np.mean(p)), 4),
        "recall_macro": round(float(np.mean(r)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "per_class": {
            "0_orig": {
                "precision": round(float(p[0]), 4),
                "recall": round(float(r[0]), 4),
                "f1": round(float(f1[0]), 4),
                "support": int(sup[0]),
            },
            "1_manipulated": {
                "precision": round(float(p[1]), 4),
                "recall": round(float(r[1]), 4),
                "f1": round(float(f1[1]), 4),
                "support": int(sup[1]),
            },
        },
        "confusion_matrix": cm.tolist(),
    }


def compute_category_and_subgroup_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    categories: np.ndarray,
    crop_retentions: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate predictions across all 9 DGM4 categories, modality groups, and off-center faces."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)
    cats = np.asarray(categories, dtype=str)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted(np.unique(cats).tolist()):
        mask = cats == cat
        sub_true = y_true[mask]
        sub_pred = y_pred[mask]
        sub_prob = y_prob[mask]
        expected_cls = 0 if cat == "orig" else 1
        recall_at_cat = float(np.mean(sub_pred == expected_cls))
        by_category[cat] = {
            "support": int(mask.sum()),
            "target_label": expected_cls,
            "accuracy_or_recall": round(recall_at_cat, 4),
            "mean_pred_prob": round(float(np.mean(sub_prob)), 4),
        }

    # Modality subgroups
    visual_only = np.isin(cats, ["face_swap", "face_attribute"])
    text_only = np.isin(cats, ["text_swap", "text_attribute"])
    combined = np.isin(
        cats,
        [
            "face_swap&text_swap",
            "face_swap&text_attribute",
            "face_attribute&text_swap",
            "face_attribute&text_attribute",
        ],
    )
    pristine = cats == "orig"

    subgroups: dict[str, dict[str, Any]] = {}
    for name, mask in [
        ("pristine", pristine),
        ("visual_only", visual_only),
        ("text_only", text_only),
        ("combined", combined),
    ]:
        if mask.any():
            target = 0 if name == "pristine" else 1
            subgroups[name] = {
                "support": int(mask.sum()),
                "recall": round(float(np.mean(y_pred[mask] == target)), 4),
                "mean_pred_prob": round(float(np.mean(y_prob[mask])), 4),
            }

    if crop_retentions is not None:
        ret = np.asarray(crop_retentions, dtype=np.float64)
        vis_any = visual_only | combined
        off_center = vis_any & (ret < 0.5)
        centered = vis_any & (ret >= 0.5)
        for name, mask in [("vis_off_center_lt_0_5", off_center), ("vis_centered_ge_0_5", centered)]:
            if mask.any():
                subgroups[name] = {
                    "support": int(mask.sum()),
                    "recall": round(float(np.mean(y_pred[mask] == 1)), 4),
                    "mean_pred_prob": round(float(np.mean(y_prob[mask])), 4),
                }

    return {"by_category": by_category, "subgroups": subgroups}
