"""Stage B — HAMMER Modality Ablation on Dev Set.

Measures how much HAMMER's manipulation probability degrades when one modality
is blanked out on a balanced sample of DGM4 dev pairs:
  - Multimodal (normal image + caption)
  - Image-only (real image + empty/neutral caption)
  - Text-only (blank 256x256 gray image + real caption)

Outputs: reports/stage_b_modality_ablation.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.stage_b.verification_engine import VerificationEngine

DGM4_IMG_ROOT = ROOT / "data" / "processed" / "dgm4_subset"
OUT_REPORT = ROOT / "reports" / "stage_b_modality_ablation.json"
N_SAMPLES = 100


def eval_mode(scores: list[float], labels: list[int], threshold: float) -> dict:
    y_true = np.array(labels)
    y_score = np.array(scores)
    y_pred = (y_score >= threshold).astype(int)
    out = {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "mean_score_pos": round(float(y_score[y_true == 1].mean()), 4),
        "mean_score_neg": round(float(y_score[y_true == 0].mean()), 4),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
    return out


def main():
    rng = np.random.default_rng(42)
    engine = VerificationEngine()
    thr = engine._params.get("hammer_manip_threshold", 0.74)

    rows = list(csv.DictReader(open(ROOT / "data" / "manifests" / "dgm4_hammer_dev_v1.csv", encoding="utf-8")))
    orig_rows = [r for r in rows if r["manipulation_category"] == "orig"]
    manip_rows = [r for r in rows if r["manipulation_category"] != "orig"]

    n_each = N_SAMPLES // 2
    sel = (
        [orig_rows[i] for i in rng.choice(len(orig_rows), min(n_each, len(orig_rows)), replace=False)]
        + [manip_rows[i] for i in rng.choice(len(manip_rows), min(n_each, len(manip_rows)), replace=False)]
    )

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        Image.new("RGB", (256, 256), color=(128, 128, 128)).save(tmp.name)
        blank_img_path = Path(tmp.name)

    labels, mm_scores, img_only_scores, txt_only_scores = [], [], [], []
    t0 = time.perf_counter()

    try:
        for idx, row in enumerate(sel):
            img_p = DGM4_IMG_ROOT / row["image_path"]
            if not img_p.exists():
                continue
            label = int(row["overall_manipulation_label"])
            caption = row["caption"]

            r_mm = engine.predict(img_p, caption, sample_id=row["sample_id"] + "_mm")
            r_img = engine.predict(img_p, "", sample_id=row["sample_id"] + "_img")
            r_txt = engine.predict(blank_img_path, caption, sample_id=row["sample_id"] + "_txt")

            labels.append(label)
            mm_scores.append(r_mm.manipulation_score_calibrated or 0.5)
            img_only_scores.append(r_img.manipulation_score_calibrated or 0.5)
            txt_only_scores.append(r_txt.manipulation_score_calibrated or 0.5)

            if (idx + 1) % 25 == 0:
                print(f"  Ablation: {idx+1}/{len(sel)}", flush=True)
    finally:
        blank_img_path.unlink(missing_ok=True)

    report = {
        "n_samples": len(labels),
        "threshold": thr,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "multimodal": eval_mode(mm_scores, labels, thr),
        "image_only_blank_caption": eval_mode(img_only_scores, labels, thr),
        "text_only_blank_image": eval_mode(txt_only_scores, labels, thr),
        "note": (
            "Measures HAMMER modality ablation by blanking image or caption on DGM4 dev pairs. "
            "Prior Phase A3 CLIP unimodal baselines are documented separately and not conflated with HAMMER."
        ),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Modality ablation saved: {OUT_REPORT}")


if __name__ == "__main__":
    main()
