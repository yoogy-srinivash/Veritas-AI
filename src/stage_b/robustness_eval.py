"""Stage B — Robustness Evaluation Script.

Applies JPEG, Gaussian blur, and resize transforms to a sample of dev images
(original + manipulated) and measures prediction stability across transforms.

Outputs: reports/stage_b_robustness_report.json
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import csv

from src.stage_b.verification_engine import VerificationEngine

OUT_REPORT = ROOT / "reports" / "stage_b_robustness_report.json"
DGM4_IMG_ROOT = ROOT / "data" / "processed" / "dgm4_subset"
N_SAMPLES = 30  # original + manipulated, chosen deterministically


# ── Image transforms ─────────────────────────────────────────────────────────

def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


def gaussian_blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def resize_224(img: Image.Image) -> Image.Image:
    orig = img.size
    img224 = img.resize((224, 224), Image.BICUBIC)
    return img224.resize(orig, Image.BICUBIC)


TRANSFORMS = {
    "jpeg_qf96":    lambda im: jpeg_compress(im, 96),
    "jpeg_qf70":    lambda im: jpeg_compress(im, 70),
    "jpeg_qf50":    lambda im: jpeg_compress(im, 50),
    "gaussian_s1":  lambda im: gaussian_blur(im, 1.0),
    "resize_224":   lambda im: resize_224(im),
}


def run_on_tmp(engine: VerificationEngine, img: Image.Image, caption: str, label: int, sid: str) -> dict:
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.convert("RGB").save(tmp.name)
        tmp_path = Path(tmp.name)
    try:
        r = engine.predict(tmp_path, caption, sample_id=sid)
        return {
            "verdict": r.verdict,
            "manip_raw": r.manipulation_score_raw,
            "manip_cal": r.manipulation_score_calibrated,
            "syn_cal": r.synthetic_score_calibrated,
            "cons_cal": r.consistency_score_calibrated,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def main():
    rng = np.random.default_rng(42)
    engine = VerificationEngine()

    # Sample N_SAMPLES from dev split (orig + manipulated, balanced)
    dev_manifest = ROOT / "data" / "manifests" / "dgm4_hammer_dev_v1.csv"
    rows = list(csv.DictReader(open(dev_manifest, encoding="utf-8")))
    orig_rows = [r for r in rows if r["manipulation_category"] == "orig"]
    manip_rows = [r for r in rows if r["manipulation_category"] != "orig"]

    n_each = N_SAMPLES // 2
    sel_orig  = [orig_rows[i]  for i in rng.choice(len(orig_rows),  min(n_each, len(orig_rows)),  replace=False)]
    sel_manip = [manip_rows[i] for i in rng.choice(len(manip_rows), min(n_each, len(manip_rows)), replace=False)]
    sample = sel_orig + sel_manip
    print(f"Selected {len(sample)} samples for robustness evaluation.")

    results = []
    for idx, row in enumerate(sample):
        img_p = DGM4_IMG_ROOT / row["image_path"]
        if not img_p.exists():
            print(f"  Skip (missing image): {row['sample_id']}")
            continue
        try:
            img = Image.open(img_p).convert("RGB")
        except Exception as e:
            print(f"  Skip (open error): {row['sample_id']}: {e}")
            continue

        caption = row.get("caption", "")
        label   = int(row.get("overall_manipulation_label", 0))
        sid     = row["sample_id"]
        cat     = row["manipulation_category"]

        # Baseline (original image, no transform)
        t0 = time.perf_counter()
        base = run_on_tmp(engine, img, caption, label, sid)
        base_time = time.perf_counter() - t0

        entry: dict = {
            "sample_id": sid,
            "category": cat,
            "ground_truth": label,
            "baseline": base,
            "transforms": {},
        }

        base_manip = base.get("manip_cal") or 0.0

        for name, fn in TRANSFORMS.items():
            try:
                img_t = fn(img)
                res = run_on_tmp(engine, img_t, caption, label, sid + f"_{name}")
                t_manip = res.get("manip_cal") or 0.0
                entry["transforms"][name] = {
                    **res,
                    "delta_manip_cal": round(t_manip - base_manip, 4),
                    "verdict_changed": res["verdict"] != base["verdict"],
                }
            except Exception as e:
                entry["transforms"][name] = {"error": str(e)}

        results.append(entry)
        if (idx + 1) % 5 == 0:
            print(f"  Robustness: {idx+1}/{len(sample)}", flush=True)

    # ── Summary statistics ────────────────────────────────────────────────────
    summary: dict = {}
    for name in TRANSFORMS:
        changed = sum(
            1 for e in results
            if e["transforms"].get(name, {}).get("verdict_changed", False)
        )
        deltas = [
            e["transforms"][name].get("delta_manip_cal", 0.0)
            for e in results
            if "delta_manip_cal" in e["transforms"].get(name, {})
        ]
        summary[name] = {
            "n_verdict_changes": changed,
            "pct_verdict_changes": round(changed / len(results) * 100, 1) if results else 0.0,
            "mean_delta_manip_cal": round(float(np.mean(deltas)), 4) if deltas else None,
            "max_delta_manip_cal":  round(float(np.max(np.abs(deltas))), 4) if deltas else None,
        }

    report = {
        "n_samples": len(results),
        "transforms_applied": list(TRANSFORMS.keys()),
        "summary": summary,
        "abstention_conditions_documented": [
            "If jpeg_qf70 or jpeg_qf50 causes |delta_manip_cal| > 0.3 on a sample "
            "with baseline verdict REAL, flag for UNCERTAIN in production.",
            "HAMMER sensitivity to JPEG < QF80 is a known failure mode (see a7_hammer_localization_examples.json).",
        ],
        "per_sample_results": results,
    }

    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nRobustness report saved: {OUT_REPORT}")
    for name, s in summary.items():
        print(
            f"  {name:20s}: verdict_changes={s['n_verdict_changes']}/{len(results)} "
            f"({s['pct_verdict_changes']}%), "
            f"mean_delta={s['mean_delta_manip_cal']}, "
            f"max_abs_delta={s['max_delta_manip_cal']}"
        )


if __name__ == "__main__":
    main()
