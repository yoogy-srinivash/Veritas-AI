"""Metadata-only dataset shortcut diagnostic audit.

Evaluates whether non-semantic image/text metadata (dimensions, aspect ratio,
file size, JPEG quantization mean, caption/token length) predicts manipulation
labels above majority-class or balanced-class baselines.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

METADATA_FEATURE_COLS = [
    "width",
    "height",
    "aspect_ratio",
    "file_size_bytes",
    "is_jpeg",
    "has_jpeg_quantization",
    "jpeg_qtable_mean",
    "caption_char_len",
    "caption_word_len",
    "clip_token_len",
]


def _rows_to_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    mat = []
    for r in rows:
        mat.append(
            [
                float(r["width"]) if r.get("width") is not None else np.nan,
                float(r["height"]) if r.get("height") is not None else np.nan,
                float(r["aspect_ratio"]) if r.get("aspect_ratio") is not None else np.nan,
                float(r["file_size_bytes"]) if r.get("file_size_bytes") is not None else np.nan,
                1.0 if str(r.get("image_format", "")).upper() in ("JPEG", "JPG") else 0.0,
                1.0 if r.get("has_jpeg_quantization") else 0.0,
                float(r["jpeg_qtable_mean"]) if r.get("jpeg_qtable_mean") is not None else np.nan,
                float(r.get("caption_char_len", 0)),
                float(r.get("caption_word_len", 0)),
                float(r.get("clip_token_len", 0)),
            ]
        )
    return np.asarray(mat, dtype=np.float64)


def run_metadata_shortcut_audit(
    metadata_rows: list[dict[str, Any]],
    output_path: Path,
) -> dict[str, Any]:
    """Fit lightweight metadata-only classifiers on train and evaluate on val."""
    train_rows = [r for r in metadata_rows if r["split"] == "train"]
    val_rows = [r for r in metadata_rows if r["split"] == "val"]

    X_train = _rows_to_matrix(train_rows)
    X_val = _rows_to_matrix(val_rows)

    targets = {
        "overall_manipulation": ("overall_manipulation_label",),
        "visual_manipulation": ("visual_manipulation_label",),
        "textual_manipulation": ("textual_manipulation_label",),
    }

    results: dict[str, Any] = {}
    for task_name, (col,) in targets.items():
        y_train = np.asarray([int(r[col]) for r in train_rows], dtype=np.int64)
        y_val = np.asarray([int(r[col]) for r in val_rows], dtype=np.int64)

        majority_cls = int(Counter(y_train).most_common(1)[0][0])
        maj_preds = np.full_like(y_val, majority_cls)

        lr_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        lr_pipe.fit(X_train, y_train)
        lr_probs = lr_pipe.predict_proba(X_val)[:, 1]
        lr_preds = (lr_probs >= 0.5).astype(int)

        gb_pipe = HistGradientBoostingClassifier(max_depth=4, max_iter=100, random_state=42)
        gb_pipe.fit(X_train, y_train)
        gb_probs = gb_pipe.predict_proba(X_val)[:, 1]
        gb_preds = (gb_probs >= 0.5).astype(int)

        coefs = lr_pipe.named_steps["clf"].coef_[0]
        feat_coefs = {
            name: round(float(c), 4)
            for name, c in sorted(zip(METADATA_FEATURE_COLS, coefs), key=lambda x: abs(x[1]), reverse=True)
        }

        results[task_name] = {
            "val_prevalence_pos": round(float(y_val.mean()), 4),
            "majority_baseline": {
                "accuracy": round(float(accuracy_score(y_val, maj_preds)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_val, maj_preds)), 4),
                "macro_f1": round(float(f1_score(y_val, maj_preds, average="macro", zero_division=0)), 4),
            },
            "logistic_regression_metadata": {
                "accuracy": round(float(accuracy_score(y_val, lr_preds)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_val, lr_preds)), 4),
                "macro_f1": round(float(f1_score(y_val, lr_preds, average="macro")), 4),
                "roc_auc": round(float(roc_auc_score(y_val, lr_probs)), 4),
                "standardized_coefficients": feat_coefs,
            },
            "hist_gb_metadata": {
                "accuracy": round(float(accuracy_score(y_val, gb_preds)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_val, gb_preds)), 4),
                "macro_f1": round(float(f1_score(y_val, gb_preds, average="macro")), 4),
                "roc_auc": round(float(roc_auc_score(y_val, gb_probs)), 4),
            },
        }

    # Distribution by generator / outlet
    gen_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"0": 0, "1": 0})
    for r in metadata_rows:
        gen = str(r.get("generator_name", "unknown"))
        lbl = str(r["overall_manipulation_label"])
        gen_counts[gen][lbl] += 1

    report = {
        "features_audited": METADATA_FEATURE_COLS,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "tasks": results,
        "generator_outlet_class_counts": dict(gen_counts),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
