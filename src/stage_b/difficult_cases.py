"""Stage B — Difficult Case Analysis (15 curated examples).

Runs the frozen VerificationEngine on 15 carefully chosen samples covering
key failure modes, edge cases, and representative correct predictions.

Outputs: reports/stage_b_difficult_cases.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from dataclasses import asdict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.stage_b.verification_engine import VerificationEngine

DGM4_IMG_ROOT = ROOT / "data" / "processed" / "dgm4_subset"
NC_IMG_ROOT   = ROOT / "data" / "processed" / "newsclippings_subset"
GI_IMG_ROOT   = ROOT / "data" / "processed" / "genimage_a6_v2"
OUT_REPORT    = ROOT / "reports" / "stage_b_difficult_cases.json"


def pick_first_valid(rows, img_root, label_key, label_value=None, category=None, n=1):
    """Return up to n rows where image exists, optionally filtering by label/category."""
    found = []
    for r in rows:
        if label_value is not None and int(r.get(label_key, -1)) != label_value:
            continue
        if category is not None and r.get("manipulation_category", "") != category:
            continue
        img_p = img_root / r["image_path"]
        if img_p.exists():
            found.append(r)
            if len(found) >= n:
                break
    return found


def run_case(engine, case_def: dict, engine_kwargs: dict) -> dict:
    """Execute a single difficult case and return structured result."""
    img_path = case_def.get("image_path")
    result = engine.predict(
        image_path=img_path,
        caption=case_def["caption"],
        sample_id=case_def["case_id"],
    )
    correct = None
    if case_def.get("ground_truth") is not None:
        expected_verdict = case_def.get("expected_verdict")
        if expected_verdict:
            correct = result.verdict == expected_verdict

    return {
        "case_id":          case_def["case_id"],
        "description":      case_def["description"],
        "ground_truth":     case_def.get("ground_truth"),
        "expected_verdict": case_def.get("expected_verdict"),
        "image_path":       str(img_path) if img_path else None,
        "caption":          case_def["caption"],
        "verdict":          result.verdict,
        "verdict_correct":  correct,
        "manipulation_score_calibrated": result.manipulation_score_calibrated,
        "manipulation_score_raw":        result.manipulation_score_raw,
        "manipulation_types":            result.manipulation_types,
        "synthetic_score_calibrated":    result.synthetic_score_calibrated,
        "consistency_score_calibrated":  result.consistency_score_calibrated,
        "bbox_evidence":    result.bbox_evidence,
        "token_evidence":   result.token_evidence,
        "explanation":      result.explanation,
        "uncertainty_reasons": result.uncertainty_reasons,
        "processing_time_ms":  result.processing_time_ms,
    }


def main():
    engine = VerificationEngine()

    # Load manifests
    dgm4_dev_rows = list(csv.DictReader(
        open(ROOT / "data" / "manifests" / "dgm4_hammer_dev_v1.csv", encoding="utf-8")
    ))
    nc_test_rows = list(csv.DictReader(
        open(ROOT / "data" / "manifests" / "newsclippings_test_v1.csv", encoding="utf-8")
    ))

    # GenImage: pick one natural and one AI-generated
    gi_cal_rows = list(csv.DictReader(
        open(ROOT / "data" / "manifests" / "genimage_a6_cal_v2.csv", encoding="utf-8")
    ))
    gi_natural = [r for r in gi_cal_rows if int(r.get("image_origin_label", -1)) == 0
                  and (GI_IMG_ROOT / r["image_path"]).exists()]
    gi_synth   = [r for r in gi_cal_rows if int(r.get("image_origin_label", -1)) == 1
                  and (GI_IMG_ROOT / r["image_path"]).exists()]

    rng = np.random.default_rng(0)

    def pick_gi(pool, n=1):
        idxs = rng.choice(len(pool), min(n, len(pool)), replace=False).tolist()
        return [pool[i] for i in idxs]

    # ── Define 15 difficult cases ─────────────────────────────────────────────
    cases_def: list[dict] = []

    # Case 1: Pristine image, correct REAL verdict
    pristines = pick_first_valid(dgm4_dev_rows, DGM4_IMG_ROOT, "overall_manipulation_label", 0, "orig", 3)
    if pristines:
        r0 = pristines[0]
        cases_def.append({
            "case_id": "DC01_pristine_correct",
            "description": "Pristine DGM4 image. Expected REAL.",
            "ground_truth": 0,
            "expected_verdict": "REAL",
            "image_path": DGM4_IMG_ROOT / r0["image_path"],
            "caption": r0["caption"],
        })

    # Case 2: face_swap — typical manipulated sample
    face_swap = pick_first_valid(dgm4_dev_rows, DGM4_IMG_ROOT, "overall_manipulation_label", 1, "face_swap", 3)
    if face_swap:
        r1 = face_swap[0]
        cases_def.append({
            "case_id": "DC02_face_swap_detected",
            "description": "Face-swap manipulation. Expected FAKE.",
            "ground_truth": 1,
            "expected_verdict": "FAKE",
            "image_path": DGM4_IMG_ROOT / r1["image_path"],
            "caption": r1["caption"],
        })

    # Case 3: text_attribute manipulation
    text_attr = pick_first_valid(dgm4_dev_rows, DGM4_IMG_ROOT, "overall_manipulation_label", 1, "text_attribute", 2)
    if text_attr:
        r2 = text_attr[0]
        cases_def.append({
            "case_id": "DC03_text_attribute_manip",
            "description": "Text attribute manipulation (subtle). May produce UNCERTAIN.",
            "ground_truth": 1,
            "expected_verdict": None,
            "image_path": DGM4_IMG_ROOT / r2["image_path"],
            "caption": r2["caption"],
        })

    # Case 4: Combined face+text manipulation
    combined = pick_first_valid(dgm4_dev_rows, DGM4_IMG_ROOT, "overall_manipulation_label", 1, "face_swap&text_swap", 2)
    if combined:
        r3 = combined[0]
        cases_def.append({
            "case_id": "DC04_combined_manipulation",
            "description": "Combined face+text manipulation.",
            "ground_truth": 1,
            "expected_verdict": "FAKE",
            "image_path": DGM4_IMG_ROOT / r3["image_path"],
            "caption": r3["caption"],
        })

    # Case 5: face_attribute manipulation
    face_attr = pick_first_valid(dgm4_dev_rows, DGM4_IMG_ROOT, "overall_manipulation_label", 1, "face_attribute", 2)
    if face_attr:
        r4 = face_attr[0]
        cases_def.append({
            "case_id": "DC05_face_attribute_manip",
            "description": "Face attribute manipulation (subtle edit, e.g. age/gender).",
            "ground_truth": 1,
            "expected_verdict": None,
            "image_path": DGM4_IMG_ROOT / r4["image_path"],
            "caption": r4["caption"],
        })

    # Case 6: text_swap manipulation
    text_swap = pick_first_valid(dgm4_dev_rows, DGM4_IMG_ROOT, "overall_manipulation_label", 1, "text_swap", 2)
    if text_swap:
        r5 = text_swap[0]
        cases_def.append({
            "case_id": "DC06_text_swap_manip",
            "description": "Text swap manipulation (caption replaced).",
            "ground_truth": 1,
            "expected_verdict": None,
            "image_path": DGM4_IMG_ROOT / r5["image_path"],
            "caption": r5["caption"],
        })

    # Case 7: AI-generated image with honest (accurate) news-style caption
    if gi_synth:
        r6 = pick_gi(gi_synth)[0]
        cases_def.append({
            "case_id": "DC07_ai_generated_honest_caption",
            "description": "AI-generated image with a neutral/honest caption. "
                           "Synthetic origin alone should NOT produce FAKE verdict.",
            "ground_truth": 1,  # synthetic=1
            "expected_verdict": None,  # verdict depends on manipulation, not just synthetic
            "image_path": GI_IMG_ROOT / r6["image_path"],
            "caption": "A scene from a recent news event.",
        })

    # Case 8: Natural (real) image with plausible caption
    if gi_natural:
        r7 = pick_gi(gi_natural)[0]
        cases_def.append({
            "case_id": "DC08_natural_image_correct",
            "description": "Natural (real-camera) image, honest caption. Expected REAL or UNCERTAIN.",
            "ground_truth": 0,  # natural
            "expected_verdict": "REAL",
            "image_path": GI_IMG_ROOT / r7["image_path"],
            "caption": "A recent photograph from a news agency.",
        })

    # Case 9: NC mismatch — consistency detector's target
    nc_mismatch = [r for r in nc_test_rows if int(r.get("image_text_consistency_label", -1)) == 1
                   and (NC_IMG_ROOT / r["image_path"]).exists()]
    if nc_mismatch:
        r8 = nc_mismatch[0]
        cases_def.append({
            "case_id": "DC09_nc_mismatch",
            "description": "NewsCLIPpings mismatch — semantically mismatched caption "
                           "paired with an authentic image. Should NOT be FAKE (no image manipulation).",
            "ground_truth": 1,  # mismatch label
            "expected_verdict": None,
            "image_path": NC_IMG_ROOT / r8["image_path"],
            "caption": r8["caption"],
        })

    # Case 10: NC match — consistent image-caption pair
    nc_match = [r for r in nc_test_rows if int(r.get("image_text_consistency_label", -1)) == 0
                and (NC_IMG_ROOT / r["image_path"]).exists()]
    if nc_match:
        r9 = nc_match[0]
        cases_def.append({
            "case_id": "DC10_nc_consistent",
            "description": "NewsCLIPpings consistent pair. Expected REAL or UNCERTAIN.",
            "ground_truth": 0,
            "expected_verdict": "REAL",
            "image_path": NC_IMG_ROOT / r9["image_path"],
            "caption": r9["caption"],
        })

    # Case 11: Pristine image with truncated/empty caption
    if pristines and len(pristines) >= 2:
        r10 = pristines[1]
        cases_def.append({
            "case_id": "DC11_pristine_empty_caption",
            "description": "Pristine image with empty caption. Engine should handle gracefully.",
            "ground_truth": 0,
            "expected_verdict": None,
            "image_path": DGM4_IMG_ROOT / r10["image_path"],
            "caption": "",
        })

    # Case 12: Missing image path (graceful failure)
    cases_def.append({
        "case_id": "DC12_missing_image",
        "description": "Non-existent image path. Engine must return UNCERTAIN gracefully.",
        "ground_truth": None,
        "expected_verdict": "UNCERTAIN",
        "image_path": ROOT / "data" / "processed" / "nonexistent_image.jpg",
        "caption": "Some caption.",
    })

    # Case 13: Face_swap false positive risk — second pristine sample
    if pristines and len(pristines) >= 3:
        r12 = pristines[2]
        cases_def.append({
            "case_id": "DC13_pristine_fp_risk",
            "description": "Pristine image — checking false positive rate on additional sample.",
            "ground_truth": 0,
            "expected_verdict": "REAL",
            "image_path": DGM4_IMG_ROOT / r12["image_path"],
            "caption": r12["caption"],
        })

    # Case 14: Second face_swap sample
    if len(face_swap) >= 2:
        r13 = face_swap[1]
        cases_def.append({
            "case_id": "DC14_face_swap_second",
            "description": "Second face-swap sample to check consistency of FAKE detection.",
            "ground_truth": 1,
            "expected_verdict": "FAKE",
            "image_path": DGM4_IMG_ROOT / r13["image_path"],
            "caption": r13["caption"],
        })

    # Case 15: Combined face_attribute+text_swap
    fa_ts = pick_first_valid(dgm4_dev_rows, DGM4_IMG_ROOT, "overall_manipulation_label", 1, "face_attribute&text_swap", 2)
    if fa_ts:
        r14 = fa_ts[0]
        cases_def.append({
            "case_id": "DC15_combined_fa_ts",
            "description": "Combined face_attribute + text_swap manipulation.",
            "ground_truth": 1,
            "expected_verdict": None,
            "image_path": DGM4_IMG_ROOT / r14["image_path"],
            "caption": r14["caption"],
        })

    # ── Run all cases ─────────────────────────────────────────────────────────
    print(f"\nRunning {len(cases_def)} difficult cases...")
    results = []
    for i, cdef in enumerate(cases_def):
        print(f"  [{i+1}/{len(cases_def)}] {cdef['case_id']}", flush=True)
        res = run_case(engine, cdef, {})
        results.append(res)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_correct   = sum(1 for r in results if r["verdict_correct"] is True)
    n_incorrect = sum(1 for r in results if r["verdict_correct"] is False)
    n_na        = sum(1 for r in results if r["verdict_correct"] is None)

    report = {
        "n_cases": len(results),
        "n_verdict_correct":   n_correct,
        "n_verdict_incorrect": n_incorrect,
        "n_verdict_na": n_na,
        "note": "verdict_correct=null means no expected_verdict was specified (edge case or ambiguous).",
        "cases": results,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDifficult cases saved: {OUT_REPORT}")
    print(f"  Correct: {n_correct}, Incorrect: {n_incorrect}, N/A: {n_na}")


if __name__ == "__main__":
    main()
