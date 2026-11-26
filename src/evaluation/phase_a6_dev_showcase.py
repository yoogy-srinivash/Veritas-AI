"""Phase A6 development-only qualitative showcase comparing Stage A vs Phase A6
predictions across 7 scenarios (no test data accessed; human review PENDING).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import configure_local_caches, load_config
from src.inference.stage_a_pipeline import StageAVerificationPipeline


def generate_a6_dev_comparison_showcase(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    reports_dir = Path(cfg["resolved_paths"]["reports"])

    base_cases = json.loads((reports_dir / "stage_a_failure_cases.json").read_text(encoding="utf-8"))
    pipe_a = StageAVerificationPipeline(cfg=cfg, preset="stage_a", local_files_only=True)
    pipe_a6 = StageAVerificationPipeline(cfg=cfg, preset="phase_a6", backbone=pipe_a.backbone, local_files_only=True)

    rows: list[dict[str, Any]] = []
    for sc in base_cases["scenarios"]:
        img_p = Path(sc["image_path"])
        cap = str(sc["caption"])
        sid = str(sc["scenario_id"])
        oa = pipe_a.predict(img_p, cap, sample_id=sid)
        o6 = pipe_a6.predict(img_p, cap, sample_id=sid)
        rows.append(
            {
                "scenario_id": sid,
                "category": sc["category"],
                "source_manifest": sc["source_manifest"],
                "known_annotations": sc["known_annotations"],
                "stage_a": {
                    "synthetic": oa.synthetic_image_prob_raw,
                    "manipulation": oa.manipulation_prob_raw,
                    "visual": oa.visual_manipulation_prob_raw,
                    "textual": oa.textual_manipulation_prob_raw,
                    "mismatch": oa.image_text_mismatch_prob_raw,
                    "clip_cos": oa.clip_cosine_similarity,
                },
                "phase_a6": {
                    "synthetic": o6.synthetic_image_prob_raw,
                    "manipulation": o6.manipulation_prob_raw,
                    "visual": o6.visual_manipulation_prob_raw,
                    "textual": o6.textual_manipulation_prob_raw,
                    "mismatch": o6.image_text_mismatch_prob_raw,
                    "clip_cos": o6.clip_cosine_similarity,
                    "verdict": o6.verdict,
                },
                "human_review_status": "PENDING",
            }
        )

    out = {
        "purpose": "Phase A6 development-only qualitative comparison vs Stage A (no verdicts assigned).",
        "human_review_status": "PENDING",
        "scenarios": rows,
    }
    with open(reports_dir / "a6_dev_failure_examples.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    res = generate_a6_dev_comparison_showcase(load_config())
    print("A6_SHOWCASE_DONE:", json.dumps([(r["scenario_id"], r["stage_a"], r["phase_a6"]) for r in res["scenarios"]], indent=2))
