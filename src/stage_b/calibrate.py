"""Stage B — Step 2: Fit calibration on each detector.

For each of the three active detectors, runs inference on its designated
calibration split and fits a lightweight calibrator:
  - HAMMER: temperature scaling on binary logits
  - A6_Syn_MLP_128_NormCLIP: Platt scaling (logistic regression on raw probabilities)
  - C0_cosine_lr: Platt scaling on raw probabilities

Outputs calibration parameters to checkpoints/stage_b_calibration.json
and a full calibration report to reports/stage_b_calibration_report.json.
Calibration data is NEVER the same as any locked test partition.
"""

from __future__ import annotations
import csv
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(r"D:\VeritasAI")
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.config import get_project_root, load_config
from src.inference.stage_a_pipeline import StageAVerificationPipeline

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DGM4_IMG_ROOT = ROOT / "data" / "processed" / "dgm4_subset"
NC_IMG_ROOT = ROOT / "data" / "processed" / "newsclippings_subset"
GI_IMG_ROOT = ROOT / "data" / "processed" / "genimage_a6_v2"
OUT_PARAMS = ROOT / "checkpoints" / "stage_b_calibration.json"
OUT_REPORT = ROOT / "reports" / "stage_b_calibration_report.json"


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    total = len(probs)
    ece_val = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece_val += (mask.sum() / total) * abs(acc - conf)
    return float(ece_val)


def reliability_curve(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    bins = np.linspace(0, 1, n_bins + 1)
    curve = []
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        curve.append({
            "bin_low": round(float(bins[i]), 2),
            "bin_high": round(float(bins[i + 1]), 2),
            "n": n,
            "mean_confidence": round(float(probs[mask].mean()), 4),
            "mean_accuracy": round(float(labels[mask].mean()), 4),
        })
    return curve


def calibration_metrics(raw_probs: np.ndarray, cal_probs: np.ndarray, labels: np.ndarray, name: str) -> dict:
    return {
        "n": len(labels),
        "pos_rate": round(float(labels.mean()), 4),
        "before": {
            "ece": round(ece(raw_probs, labels), 4),
            "brier": round(float(brier_score_loss(labels, raw_probs)), 4),
            "nll": round(float(log_loss(labels, raw_probs)), 4),
            "accuracy_at_0.5": round(float(((raw_probs >= 0.5) == labels).mean()), 4),
        },
        "after": {
            "ece": round(ece(cal_probs, labels), 4),
            "brier": round(float(brier_score_loss(labels, cal_probs)), 4),
            "nll": round(float(log_loss(labels, cal_probs)), 4),
            "accuracy_at_0.5": round(float(((cal_probs >= 0.5) == labels).mean()), 4),
        },
        "reliability_curve_before": reliability_curve(raw_probs, labels),
        "reliability_curve_after": reliability_curve(cal_probs, labels),
    }


def temperature_scale(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit temperature T on logits using NLL minimisation."""
    from scipy.optimize import minimize_scalar

    def nll(T):
        scaled = logits / max(T, 1e-6)
        probs = 1.0 / (1.0 + np.exp(-scaled))
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        return float(log_loss(labels, probs))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def platt_scale(raw_probs: np.ndarray, labels: np.ndarray) -> LogisticRegression:
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    lr.fit(raw_probs.reshape(-1, 1), labels)
    return lr


def resolve_dgm4_img(rel: str) -> Path:
    return DGM4_IMG_ROOT / rel


def resolve_nc_img(rel: str) -> Path:
    return NC_IMG_ROOT / rel


def resolve_gi_img(rel: str) -> Path:
    p = GI_IMG_ROOT / rel
    if p.exists():
        return p
    return GI_IMG_ROOT / rel.split("/", 1)[-1] if "/" in rel else p


def main():
    cfg = load_config()
    pipe = StageAVerificationPipeline(cfg=cfg, preset="phase_a7", local_files_only=True)
    params: dict = {}
    report: dict = {}

    # ── 1. HAMMER temperature scaling on HAMMER-disjoint DGM4 cal ──────────────
    print("\n=== 1. HAMMER calibration (temperature scaling) ===")
    cal_rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / "dgm4_hammer_cal_v1.csv", encoding="utf-8")))
    logits_list, labels_hammer = [], []
    t0 = time.perf_counter()
    for idx, row in enumerate(cal_rows):
        img_p = resolve_dgm4_img(row["image_path"])
        try:
            out = pipe.predict(img_p, row["caption"], sample_id=row["sample_id"])
            if out.manipulation_prob_raw is None:
                continue
            p = float(out.manipulation_prob_raw)
            p = np.clip(p, 1e-7, 1 - 1e-7)
            logit = float(np.log(p / (1 - p)))
            logits_list.append(logit)
            labels_hammer.append(int(row["overall_manipulation_label"]))
        except Exception as e:
            print(f"  Skip {row['sample_id']}: {e}")
        if (idx + 1) % 100 == 0:
            print(f"  HAMMER cal: {idx+1}/{len(cal_rows)}", flush=True)

    logits_arr = np.array(logits_list)
    labels_arr = np.array(labels_hammer)
    raw_probs_hammer = 1.0 / (1.0 + np.exp(-logits_arr))
    T_hammer = temperature_scale(logits_arr, labels_arr)
    cal_logits_hammer = logits_arr / T_hammer
    cal_probs_hammer = 1.0 / (1.0 + np.exp(-cal_logits_hammer))
    elapsed_hammer = time.perf_counter() - t0
    print(f"  T_hammer={T_hammer:.4f}, elapsed={elapsed_hammer:.1f}s")
    params["hammer_temperature"] = T_hammer
    report["hammer_binary"] = calibration_metrics(raw_probs_hammer, cal_probs_hammer, labels_arr, "hammer")
    report["hammer_binary"]["temperature"] = T_hammer
    report["hammer_binary"]["n_cal"] = len(labels_arr)
    report["hammer_binary"]["elapsed_sec"] = round(elapsed_hammer, 2)

    # ── 2. GenImage synthetic-image Platt scaling ──────────────────────────────
    print("\n=== 2. Synthetic detector Platt scaling ===")
    gi_rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / "genimage_a6_cal_v2.csv", encoding="utf-8")))
    raw_syn, labels_syn = [], []
    t0 = time.perf_counter()
    for idx, row in enumerate(gi_rows):
        img_p = resolve_gi_img(row["image_path"])
        if not img_p.exists():
            # Try alternate path under genimage_a6_v2 root
            img_p2 = GI_IMG_ROOT / Path(row["image_path"]).name
            if not img_p2.exists():
                continue
            img_p = img_p2
        try:
            out = pipe.predict(img_p, "News photograph.", sample_id=row["sample_id"])
            if out.synthetic_image_prob_raw is not None:
                raw_syn.append(float(out.synthetic_image_prob_raw))
                labels_syn.append(int(row["image_origin_label"]))
        except Exception as e:
            print(f"  Skip {row['sample_id']}: {e}")
        if (idx + 1) % 100 == 0:
            print(f"  Syn cal: {idx+1}/{len(gi_rows)}", flush=True)

    raw_syn_arr = np.array(raw_syn)
    labels_syn_arr = np.array(labels_syn)
    platt_syn = platt_scale(raw_syn_arr, labels_syn_arr)
    cal_syn_arr = platt_syn.predict_proba(raw_syn_arr.reshape(-1, 1))[:, 1]
    elapsed_syn = time.perf_counter() - t0
    print(f"  Syn Platt a={platt_syn.coef_[0][0]:.4f} b={platt_syn.intercept_[0]:.4f}, elapsed={elapsed_syn:.1f}s")
    params["syn_platt_coef"] = float(platt_syn.coef_[0][0])
    params["syn_platt_intercept"] = float(platt_syn.intercept_[0])
    report["synthetic_image"] = calibration_metrics(raw_syn_arr, cal_syn_arr, labels_syn_arr, "syn")
    report["synthetic_image"]["platt_coef"] = params["syn_platt_coef"]
    report["synthetic_image"]["platt_intercept"] = params["syn_platt_intercept"]
    report["synthetic_image"]["n_cal"] = len(labels_syn_arr)
    report["synthetic_image"]["elapsed_sec"] = round(elapsed_syn, 2)

    # ── 3. NewsCLIPpings consistency Platt scaling ─────────────────────────────
    print("\n=== 3. Consistency detector Platt scaling ===")
    nc_rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / "newsclippings_cal_v1.csv", encoding="utf-8")))
    raw_cons, labels_cons = [], []
    t0 = time.perf_counter()
    for idx, row in enumerate(nc_rows):
        img_p = resolve_nc_img(row["image_path"])
        if not img_p.exists():
            continue
        try:
            out = pipe.predict(img_p, row["caption"], sample_id=row["sample_id"])
            if out.image_text_mismatch_prob_raw is not None:
                raw_cons.append(float(out.image_text_mismatch_prob_raw))
                labels_cons.append(int(row["image_text_consistency_label"]))
        except Exception as e:
            print(f"  Skip {row['sample_id']}: {e}")
        if (idx + 1) % 100 == 0:
            print(f"  NC cal: {idx+1}/{len(nc_rows)}", flush=True)

    raw_cons_arr = np.array(raw_cons)
    labels_cons_arr = np.array(labels_cons)
    platt_cons = platt_scale(raw_cons_arr, labels_cons_arr)
    cal_cons_arr = platt_cons.predict_proba(raw_cons_arr.reshape(-1, 1))[:, 1]
    elapsed_cons = time.perf_counter() - t0
    print(f"  Cons Platt a={platt_cons.coef_[0][0]:.4f} b={platt_cons.intercept_[0]:.4f}, elapsed={elapsed_cons:.1f}s")
    params["cons_platt_coef"] = float(platt_cons.coef_[0][0])
    params["cons_platt_intercept"] = float(platt_cons.intercept_[0])
    report["consistency"] = calibration_metrics(raw_cons_arr, cal_cons_arr, labels_cons_arr, "cons")
    report["consistency"]["platt_coef"] = params["cons_platt_coef"]
    report["consistency"]["platt_intercept"] = params["cons_platt_intercept"]
    report["consistency"]["n_cal"] = len(labels_cons_arr)
    report["consistency"]["elapsed_sec"] = round(elapsed_cons, 2)

    # ── 4. Determine decision thresholds on dev (not test) ───────────────────
    print("\n=== 4. Threshold selection on HAMMER dev split ===")
    dev_rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / "dgm4_hammer_dev_v1.csv", encoding="utf-8")))
    # Sample up to 500 for threshold search to avoid long runtime
    rng = np.random.default_rng(42)
    dev_sample = [dev_rows[i] for i in rng.choice(len(dev_rows), min(500, len(dev_rows)), replace=False)]
    raw_dev, cal_dev, labels_dev = [], [], []
    t0 = time.perf_counter()
    for idx, row in enumerate(dev_sample):
        img_p = resolve_dgm4_img(row["image_path"])
        try:
            out = pipe.predict(img_p, row["caption"], sample_id=row["sample_id"])
            if out.manipulation_prob_raw is None:
                continue
            p = float(out.manipulation_prob_raw)
            p = np.clip(p, 1e-7, 1 - 1e-7)
            logit = float(np.log(p / (1 - p)))
            raw_p = float(1.0 / (1.0 + np.exp(-logit)))
            cal_p = float(1.0 / (1.0 + np.exp(-logit / T_hammer)))
            raw_dev.append(raw_p)
            cal_dev.append(cal_p)
            labels_dev.append(int(row["overall_manipulation_label"]))
        except Exception:
            pass
        if (idx + 1) % 100 == 0:
            print(f"  Dev: {idx+1}/{len(dev_sample)}", flush=True)

    cal_dev_arr = np.array(cal_dev)
    labels_dev_arr = np.array(labels_dev)

    # Sweep thresholds for balanced accuracy maximisation on dev
    best_bal_acc, best_t = 0.0, 0.5
    for t in np.arange(0.3, 0.75, 0.01):
        pred = (cal_dev_arr >= t).astype(int)
        tp = ((pred == 1) & (labels_dev_arr == 1)).sum()
        tn = ((pred == 0) & (labels_dev_arr == 0)).sum()
        fn = ((pred == 1) & (labels_dev_arr == 0)).sum()
        fp = ((pred == 0) & (labels_dev_arr == 1)).sum()
        sen = tp / (tp + fp) if (tp + fp) > 0 else 0
        spe = tn / (tn + fn) if (tn + fn) > 0 else 0
        bal = (sen + spe) / 2
        if bal > best_bal_acc:
            best_bal_acc = bal
            best_t = round(float(t), 2)
    print(f"  Best manipulation threshold on dev: {best_t} (balanced_acc={best_bal_acc:.4f})")
    params["hammer_manip_threshold"] = best_t

    # Conservative abstention thresholds: abstain if calibrated p in [low, high]
    params["hammer_manip_abstain_low"] = 0.30
    params["hammer_manip_abstain_high"] = 0.65
    params["syn_abstain_low"] = 0.25
    params["syn_abstain_high"] = 0.75
    params["cons_mismatch_threshold"] = 0.55
    params["jpeg_sensitivity_note"] = (
        "HAMMER is sensitive to JPEG recompression artifacts (QF<80). "
        "If raw manipulation_prob > 0.95 but syn_prob < 0.1 and cos_sim > 0.25, "
        "flag as UNCERTAIN rather than FAKE."
    )

    elapsed_dev = time.perf_counter() - t0
    report["threshold_selection"] = {
        "method": "balanced_accuracy_sweep_on_dev_sample",
        "dev_n": len(labels_dev_arr),
        "best_hammer_manip_threshold": best_t,
        "best_balanced_accuracy_on_dev": round(best_bal_acc, 4),
        "elapsed_sec": round(elapsed_dev, 2),
    }

    # Save
    OUT_PARAMS.write_text(json.dumps(params, indent=2), encoding="utf-8")
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nCalibration parameters saved: {OUT_PARAMS}")
    print(f"Calibration report saved: {OUT_REPORT}")


if __name__ == "__main__":
    main()
