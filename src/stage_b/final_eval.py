"""Stage B — Final Evaluation on Locked Test Sets.

Evaluates the frozen VerificationEngine on:
  1. DGM4 test (donor-disjoint) — primary benchmark
  2. DGM4 test (original split) — secondary
  3. NewsCLIPpings test — consistency detector only
  4. GenImage seen + unseen — synthetic detector only

IMPORTANT: Run ONLY after stage_b_frozen_config.json is finalised.
Test sets are locked and must not be used for any calibration or threshold tuning.

Outputs:
  reports/stage_b_final_eval_dgm4.json
  reports/stage_b_final_eval_nc.json
  reports/stage_b_final_eval_genimage.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.stage_b.verification_engine import VerificationEngine

DGM4_IMG_ROOT = ROOT / "data" / "processed" / "dgm4_subset"
NC_IMG_ROOT   = ROOT / "data" / "processed" / "newsclippings_subset"
GI_IMG_ROOT   = ROOT / "data" / "processed" / "genimage_a6_v2"

OUT_DGM4     = ROOT / "reports" / "stage_b_final_eval_dgm4.json"
OUT_NC       = ROOT / "reports" / "stage_b_final_eval_nc.json"
OUT_GENIMAGE = ROOT / "reports" / "stage_b_final_eval_genimage.json"


# ── Metric helpers ────────────────────────────────────────────────────────────

def cls_metrics(y_true, y_score, threshold: float, verdicts: list[str] | None = None) -> dict:
    """Compute classification metrics; handle UNCERTAIN verdicts as abstentions."""
    y_true_arr  = np.array(y_true)
    y_score_arr = np.array(y_score)

    if verdicts is not None:
        accepted_mask = np.array([v in ("REAL", "FAKE") for v in verdicts])
    else:
        accepted_mask = np.ones(len(y_true_arr), dtype=bool)

    n_total    = len(y_true_arr)
    n_accepted = int(accepted_mask.sum())
    n_abstain  = n_total - n_accepted
    abstain_rate = n_abstain / n_total if n_total > 0 else 0.0

    # Compute accepted-only metrics
    if n_accepted == 0:
        return {
            "n_total": n_total,
            "n_accepted": 0,
            "n_abstained": n_abstain,
            "abstain_rate": abstain_rate,
            "note": "All samples abstained.",
        }

    ya = y_true_arr[accepted_mask]
    sa = y_score_arr[accepted_mask]
    pred_a = (sa >= threshold).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(ya, pred_a, average="macro", zero_division=0)
    cm = confusion_matrix(ya, pred_a).tolist()

    out: dict = {
        "n_total":      n_total,
        "n_accepted":   n_accepted,
        "n_abstained":  n_abstain,
        "abstain_rate": round(abstain_rate, 4),
        "threshold":    threshold,
        "accuracy":     round(float(accuracy_score(ya, pred_a)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(ya, pred_a)), 4),
        "precision_macro":   round(float(prec), 4),
        "recall_macro":      round(float(rec), 4),
        "f1_macro":          round(float(f1), 4),
        "confusion_matrix":  cm,
    }

    # Class-wise
    prc_cl, rec_cl, f1_cl, sup_cl = precision_recall_fscore_support(
        ya, pred_a, average=None, zero_division=0
    )
    for i, (p, r, f, s) in enumerate(zip(prc_cl, rec_cl, f1_cl, sup_cl)):
        name = "pristine" if i == 0 else "manipulated"
        out[f"{name}_precision"] = round(float(p), 4)
        out[f"{name}_recall"]    = round(float(r), 4)
        out[f"{name}_f1"]        = round(float(f), 4)
        out[f"{name}_support"]   = int(s)

    # Probabilistic metrics (need both classes present)
    if len(np.unique(ya)) == 2:
        try:
            out["roc_auc"] = round(float(roc_auc_score(ya, sa)), 4)
        except Exception:
            out["roc_auc"] = None
        try:
            out["pr_auc"]  = round(float(average_precision_score(ya, sa)), 4)
        except Exception:
            out["pr_auc"]  = None

    if verdicts is not None and len(np.unique(y_true_arr)) == 2:
        try:
            out["full_set_roc_auc"] = round(float(roc_auc_score(y_true_arr, y_score_arr)), 4)
        except Exception:
            out["full_set_roc_auc"] = None
        try:
            out["full_set_pr_auc"] = round(float(average_precision_score(y_true_arr, y_score_arr)), 4)
        except Exception:
            out["full_set_pr_auc"] = None

    return out


def localization_iou(pred_boxes: list, gt_boxes: list) -> dict:
    """Compute IOU@50 and IOU@75 for image region localization."""
    if not pred_boxes or not gt_boxes:
        return {"n": 0, "note": "No localizable samples."}
    ious = []
    for pb, gb in zip(pred_boxes, gt_boxes):
        if pb is None or gb is None:
            continue
        px1, py1, px2, py2 = pb
        gx1, gy1, gx2, gy2 = gb
        ix1 = max(px1, gx1); iy1 = max(py1, gy1)
        ix2 = min(px2, gx2); iy2 = min(py2, gy2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        pred_area = (px2 - px1) * (py2 - py1)
        gt_area   = (gx2 - gx1) * (gy2 - gy1)
        union = pred_area + gt_area - inter
        ious.append(inter / union if union > 0 else 0.0)
    if not ious:
        return {"n": 0, "note": "No IoU-computable pairs."}
    ious_arr = np.array(ious)
    return {
        "n": len(ious_arr),
        "mean_iou":   round(float(ious_arr.mean()), 4),
        "iou_at_50":  round(float((ious_arr >= 0.50).mean()), 4),
        "iou_at_75":  round(float((ious_arr >= 0.75).mean()), 4),
    }


def resolve_gi(rel: str) -> Path:
    p = GI_IMG_ROOT / rel
    if p.exists():
        return p
    # Try without generator subdirectory
    parts = Path(rel).parts
    if len(parts) >= 2:
        return GI_IMG_ROOT / Path(*parts[1:])
    return p


# ── Evaluation runners ────────────────────────────────────────────────────────

def _load_dgm4_test_annotations() -> dict[str, dict]:
    meta_path = ROOT / "data" / "raw" / "dgm4" / "metadata" / "test.json"
    if not meta_path.exists():
        return {}
    data = json.load(open(meta_path, encoding="utf-8"))
    return {item["image"]: item for item in data if "image" in item}


def eval_dgm4(engine: VerificationEngine, manifest: str, split_name: str) -> dict:
    rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / manifest, encoding="utf-8")))
    print(f"\n=== DGM4 eval: {split_name} ({len(rows)} rows) ===")
    meta_by_img = _load_dgm4_test_annotations()

    y_true, y_score_manip, verdicts, categories = [], [], [], []
    pred_bboxes, gt_bboxes = [], []
    token_f1s = []
    skip_missing = 0
    t_start = time.perf_counter()

    for idx, row in enumerate(rows):
        img_p = DGM4_IMG_ROOT / row["image_path"]
        if not img_p.exists():
            skip_missing += 1
            continue
        label = int(row["overall_manipulation_label"])
        try:
            r = engine.predict(img_p, row["caption"], sample_id=row["sample_id"])
            score = r.manipulation_score_calibrated if r.manipulation_score_calibrated is not None else 0.5
            y_true.append(label)
            y_score_manip.append(score)
            verdicts.append(r.verdict)
            categories.append(row["manipulation_category"])

            # Localization — only for manipulated samples with ground-truth annotations
            meta = meta_by_img.get(row["image_path"], {})
            gt_box = meta.get("fake_image_box")
            if label == 1 and gt_box and len(gt_box) == 4 and r.bbox_evidence is not None:
                pred_bboxes.append(r.bbox_evidence)
                gt_bboxes.append(gt_box)

            gt_tok_pos = meta.get("fake_text_pos")
            if label == 1 and gt_tok_pos:
                words = row["caption"].split()
                gt_words = {words[i].lower().strip(".,!?\"'") for i in gt_tok_pos if 0 <= i < len(words)}
                pred_words = {t["token"].lower().lstrip("#").strip(".,!?\"'") for t in (r.token_evidence or [])}
                if gt_words:
                    inter = len(gt_words & pred_words)
                    prec = inter / len(pred_words) if pred_words else 0.0
                    rec = inter / len(gt_words)
                    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                    token_f1s.append(f1)
        except Exception as e:
            print(f"  Skip {row.get('sample_id', idx)}: {e}")
        if (idx + 1) % 200 == 0:
            print(f"  {idx+1}/{len(rows)}", flush=True)

    elapsed = time.perf_counter() - t_start
    p = engine._params
    thr = p.get("hammer_manip_threshold", 0.50)

    result = cls_metrics(y_true, y_score_manip, threshold=thr, verdicts=verdicts)
    result["split"] = split_name
    result["manifest"] = manifest
    result["n_missing_images"] = skip_missing
    result["elapsed_sec"] = round(elapsed, 2)

    # Per-category breakdown
    cat_results: dict = defaultdict(lambda: {"y_true": [], "y_score": [], "verdicts": []})
    for label, score, verdict, cat in zip(y_true, y_score_manip, verdicts, categories):
        cat_results[cat]["y_true"].append(label)
        cat_results[cat]["y_score"].append(score)
        cat_results[cat]["verdicts"].append(verdict)
    per_cat: dict = {}
    for cat, d in cat_results.items():
        per_cat[cat] = cls_metrics(d["y_true"], d["y_score"], threshold=thr, verdicts=d["verdicts"])
    result["per_category"] = per_cat

    # Localization
    loc = localization_iou(pred_bboxes, gt_bboxes)
    loc["token_localization"] = {
        "n": len(token_f1s),
        "mean_word_f1": round(float(np.mean(token_f1s)), 4) if token_f1s else None,
    }
    result["localization"] = loc

    return result


def eval_nc(engine: VerificationEngine) -> dict:
    rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / "newsclippings_test_v1.csv", encoding="utf-8")))
    print(f"\n=== NC eval ({len(rows)} rows) ===")

    y_true, y_score, verdicts = [], [], []
    skip = 0
    t_start = time.perf_counter()

    for idx, row in enumerate(rows):
        img_p = NC_IMG_ROOT / row["image_path"]
        if not img_p.exists():
            skip += 1
            continue
        label = int(row["image_text_consistency_label"])
        try:
            r = engine.predict(img_p, row["caption"], sample_id=row.get("sample_id", str(idx)))
            score = r.consistency_score_calibrated if r.consistency_score_calibrated is not None else 0.5
            y_true.append(label)
            y_score.append(score)
            verdicts.append(r.verdict)
        except Exception as e:
            print(f"  Skip: {e}")
        if (idx + 1) % 100 == 0:
            print(f"  {idx+1}/{len(rows)}", flush=True)

    elapsed = time.perf_counter() - t_start
    p = engine._params
    thr = p.get("cons_mismatch_threshold", 0.55)

    result = cls_metrics(y_true, y_score, threshold=thr)
    result["split"] = "newsclippings_test"
    result["note"] = "Only image_text_consistency_label is valid here; NC is not a manipulation benchmark."
    result["n_missing_images"] = skip
    result["elapsed_sec"] = round(elapsed, 2)
    return result


def eval_genimage(engine: VerificationEngine, manifest: str, split_name: str) -> dict:
    rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / manifest, encoding="utf-8")))
    print(f"\n=== GenImage eval: {split_name} ({len(rows)} rows) ===")

    y_true, y_score, verdicts = [], [], []
    skip = 0
    t_start = time.perf_counter()

    for idx, row in enumerate(rows):
        img_p = resolve_gi(row["image_path"])
        if not img_p.exists():
            skip += 1
            continue
        label = int(row["image_origin_label"])
        try:
            r = engine.predict(img_p, "News photograph.", sample_id=row.get("sample_id", str(idx)))
            score = r.synthetic_score_calibrated if r.synthetic_score_calibrated is not None else 0.5
            y_true.append(label)
            y_score.append(score)
            verdicts.append(r.verdict)
        except Exception as e:
            print(f"  Skip: {e}")
        if (idx + 1) % 200 == 0:
            print(f"  {idx+1}/{len(rows)}", flush=True)

    elapsed = time.perf_counter() - t_start
    p = engine._params
    thr = 0.5  # Binary synthetic threshold

    result = cls_metrics(y_true, y_score, threshold=thr)
    result["split"] = split_name
    result["manifest"] = manifest
    result["n_missing_images"] = skip
    result["elapsed_sec"] = round(elapsed, 2)
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    frozen_config = ROOT / "checkpoints" / "stage_b_frozen_config.json"
    if not frozen_config.exists():
        print("ERROR: stage_b_frozen_config.json not found. Create it before running final eval.")
        sys.exit(1)

    cal_params = ROOT / "checkpoints" / "stage_b_calibration.json"
    if not cal_params.exists():
        print("ERROR: stage_b_calibration.json not found. Run calibrate.py first.")
        sys.exit(1)

    engine = VerificationEngine()

    # ── DGM4 (donor-disjoint) — primary ──────────────────────────────────────
    dgm4_primary = eval_dgm4(engine, "dgm4_test_donor_disjoint_v1.csv", "dgm4_test_donor_disjoint")
    dgm4_secondary = eval_dgm4(engine, "dgm4_test_dgm4_v1.csv", "dgm4_test_original_split")

    dgm4_report = {
        "primary_benchmark": dgm4_primary,
        "secondary_benchmark": dgm4_secondary,
        "note": (
            "DGM4 val was used for HAMMER checkpoint selection by original authors "
            "and is therefore a development evaluation split. "
            "dgm4_test_donor_disjoint_v1 is the primary locked benchmark."
        ),
    }
    OUT_DGM4.write_text(json.dumps(dgm4_report, indent=2), encoding="utf-8")
    print(f"\nDGM4 eval saved: {OUT_DGM4}")

    # ── NewsCLIPpings test ────────────────────────────────────────────────────
    nc_report = eval_nc(engine)
    OUT_NC.write_text(json.dumps(nc_report, indent=2), encoding="utf-8")
    print(f"NC eval saved: {OUT_NC}")

    # ── GenImage seen + unseen ────────────────────────────────────────────────
    gi_seen   = eval_genimage(engine, "genimage_a6_test_seen_v2.csv",   "genimage_seen")
    gi_unseen = eval_genimage(engine, "genimage_a6_test_unseen_v2.csv", "genimage_unseen")
    gi_report = {
        "seen":   gi_seen,
        "unseen": gi_unseen,
        "note": "GenImage evaluates the synthetic-image detector (A6_Syn_MLP_128_NormCLIP) only.",
    }
    OUT_GENIMAGE.write_text(json.dumps(gi_report, indent=2), encoding="utf-8")
    print(f"GenImage eval saved: {OUT_GENIMAGE}")


if __name__ == "__main__":
    main()
