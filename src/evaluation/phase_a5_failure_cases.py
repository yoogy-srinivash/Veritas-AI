"""Phase A5 (Section 9): Development-only qualitative failure & complementarity showcase.

Constructs 7 reviewable scenarios strictly from development data (`newsclippings_val_v1.csv`,
`dgm4_val_dgm4_v1.csv`, `genimage_eval_v1.csv` non-test-locked samples) without fabricating
factual ground truth or assigning REAL/FAKE verdicts. Human review status stays PENDING.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.inference.stage_a_pipeline import StageAVerificationPipeline


def generate_dev_failure_showcase(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    nc_val = load_frozen_manifest(manifests_dir / "newsclippings_val_v1.csv")
    dgm4_val = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    gen_eval = load_frozen_manifest(manifests_dir / "genimage_eval_v1.csv")

    nc_root = Path(cfg["resolved_paths"]["data_processed"]) / "newsclippings_subset"
    dgm4_root = Path(cfg["resolved_paths"]["data_processed"]) / "dgm4_subset"
    gi_root = Path(cfg["resolved_paths"]["data_processed"]) / "genimage_subset"

    # 1. Genuine photo with accurate caption (NewsCLIPpings val matched)
    nc_match_row = nc_val[nc_val["image_text_consistency_label"].astype(str) == "0"].iloc[0]
    # 2. Genuine photo with plausible but incorrect caption (person_sbert_text_text or high-sim clip mismatch in val)
    nc_hard = nc_val[
        (nc_val["image_text_consistency_label"].astype(str) == "1")
        & (nc_val["manipulation_category"].isin(["person_sbert_text_text", "scene_resnet_place"]))
    ].iloc[0]
    # 3. Genuine photo with an unrelated caption (synthetic contrasting mismatch using unrelated caption from nc_val)
    nc_unrel_cap = str(nc_val[nc_val["image_text_consistency_label"].astype(str) == "0"].iloc[-1]["caption"])
    # 4 & 5. AI-generated artwork (GenImage BigGAN/SD1.5 synthetic) honestly disclosed vs deceptively captioned
    gi_fake = gen_eval[
        (gen_eval["image_origin_label"].astype(str) == "1")
        & (gen_eval["generator_name"].isin(["BigGAN", "stable_diffusion_v_1_5"]))
    ].iloc[0]
    # 6. Manipulated image (DGM4 face_swap val sample) with its unaltered caption
    dgm4_face = dgm4_val[dgm4_val["manipulation_category"] == "face_swap"].iloc[0]
    # 7. Real photo paired with a specific external historical/factual claim requiring external evidence
    nc_specific_claim = nc_val[nc_val["image_text_consistency_label"].astype(str) == "0"].iloc[1]

    scenarios = [
        {
            "scenario_id": "1_genuine_accurate_caption",
            "category": "Genuine photograph with an accurate caption",
            "source_manifest": "newsclippings_val_v1.csv",
            "source_sample_id": str(nc_match_row["sample_id"]),
            "image_abs_path": nc_root / str(nc_match_row["image_path"]),
            "caption": str(nc_match_row["caption"]),
            "known_annotations": {"image_origin": "real_news_photo", "consistency": "matched_original"},
            "factual_ground_truth": "not_verified_without_external_evidence",
        },
        {
            "scenario_id": "2_genuine_plausible_incorrect_caption",
            "category": "Genuine photograph with a plausible but incorrect caption",
            "source_manifest": "newsclippings_val_v1.csv",
            "source_sample_id": str(nc_hard["sample_id"]),
            "image_abs_path": nc_root / str(nc_hard["image_path"]),
            "caption": str(nc_hard["caption"]),
            "known_annotations": {"image_origin": "real_news_photo", "consistency": f"mismatched ({nc_hard['manipulation_category']})"},
            "factual_ground_truth": "not_verified_without_external_evidence",
        },
        {
            "scenario_id": "3_genuine_unrelated_caption",
            "category": "Genuine photograph with an unrelated caption",
            "source_manifest": "newsclippings_val_v1.csv (constructed dev mismatch)",
            "source_sample_id": f"{nc_match_row['sample_id']}_x_unrelated",
            "image_abs_path": nc_root / str(nc_match_row["image_path"]),
            "caption": nc_unrel_cap,
            "known_annotations": {"image_origin": "real_news_photo", "consistency": "unrelated_dev_caption"},
            "factual_ground_truth": "not_verified_without_external_evidence",
        },
        {
            "scenario_id": "4_ai_image_honestly_disclosed",
            "category": "AI-generated image honestly disclosed as synthetic",
            "source_manifest": "genimage_eval_v1.csv",
            "source_sample_id": f"{gi_fake['sample_id']}_disclosed",
            "image_abs_path": gi_root / str(gi_fake["image_path"]),
            "caption": f"AI-generated synthetic artwork rendered by {gi_fake['generator_name']} for illustration.",
            "known_annotations": {"image_origin": f"synthetic ({gi_fake['generator_name']})", "intent": "honestly_disclosed"},
            "factual_ground_truth": "not_applicable_synthetic_disclosure",
        },
        {
            "scenario_id": "5_ai_image_deceptive_real_claim",
            "category": "AI-generated image deceptively presented as a real photograph",
            "source_manifest": "genimage_eval_v1.csv",
            "source_sample_id": f"{gi_fake['sample_id']}_deceptive",
            "image_abs_path": gi_root / str(gi_fake["image_path"]),
            "caption": "Unedited breaking photograph captured on location by an eyewitness today.",
            "known_annotations": {"image_origin": f"synthetic ({gi_fake['generator_name']})", "intent": "deceptive_provenance_claim"},
            "factual_ground_truth": "not_verified_without_external_evidence",
        },
        {
            "scenario_id": "6_manipulated_face_consistent_caption",
            "category": "Manipulated image (face swap) with otherwise original caption",
            "source_manifest": "dgm4_val_dgm4_v1.csv",
            "source_sample_id": str(dgm4_face["sample_id"]),
            "image_abs_path": dgm4_root / str(dgm4_face["image_path"]),
            "caption": str(dgm4_face["caption"]),
            "known_annotations": {"visual_manipulation": "face_swap", "textual_manipulation": "none (0)"},
            "factual_ground_truth": "not_verified_without_external_evidence",
        },
        {
            "scenario_id": "7_specific_external_evidence_claim",
            "category": "Specific factual claim requiring external verification",
            "source_manifest": "newsclippings_val_v1.csv",
            "source_sample_id": f"{nc_specific_claim['sample_id']}_external_claim_probe",
            "image_abs_path": nc_root / str(nc_specific_claim["image_path"]),
            "caption": str(nc_specific_claim["caption"]) + " — Official report confirmed an exact $4.72B casualty-relief budget on March 14.",
            "known_annotations": {"image_origin": "real_news_photo", "note": "numeric/factual audit beyond Stage A image-text consistency"},
            "factual_ground_truth": "unknown_requires_external_source_verification",
        },
    ]

    pipe = StageAVerificationPipeline(cfg=cfg, local_files_only=True)
    records: list[dict[str, Any]] = []
    for sc in scenarios:
        out = pipe.predict(sc["image_abs_path"], sc["caption"], sample_id=sc["scenario_id"])
        records.append(
            {
                "scenario_id": sc["scenario_id"],
                "category": sc["category"],
                "source_manifest": sc["source_manifest"],
                "source_sample_id": sc["source_sample_id"],
                "image_path": str(sc["image_abs_path"]),
                "caption": sc["caption"],
                "known_annotations": sc["known_annotations"],
                "factual_ground_truth": sc["factual_ground_truth"],
                "specialist_outputs": {
                    "synthetic_image_prob_raw": out.synthetic_image_prob_raw,
                    "manipulation_prob_raw": out.manipulation_prob_raw,
                    "visual_manipulation_prob_raw": out.visual_manipulation_prob_raw,
                    "textual_manipulation_prob_raw": out.textual_manipulation_prob_raw,
                    "image_text_mismatch_prob_raw": out.image_text_mismatch_prob_raw,
                    "clip_cosine_similarity": out.clip_cosine_similarity,
                    "verdict": out.verdict,
                    "calibrated_confidence": out.calibrated_confidence,
                },
                "model_status": out.model_status,
                "human_review_status": "PENDING",
                "human_review_notes": "",
            }
        )

    payload = {
        "purpose": "Phase A5 development-only qualitative complementarity & failure inspection (no verdicts assigned).",
        "human_review_status": "PENDING",
        "scenarios": records,
    }
    with open(reports_dir / "stage_a_failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    res = generate_dev_failure_showcase(load_config())
    print("DEV_SHOWCASE_DONE:", json.dumps([(s["scenario_id"], s["specialist_outputs"]) for s in res["scenarios"]], indent=2))
