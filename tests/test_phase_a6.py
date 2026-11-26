"""Phase A6 automated verification tests: Stage A preservation, 28.4k DGM4 expansion
leakage checks, separate 6.9k GenImage v2 seen/unseen isolation, frozen A6 checksums,
and extended StageAVerificationPipeline(preset='phase_a6') end-to-end checks."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.config import get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256, normalize_caption_for_dedup
from src.data.eligibility import extract_donor_id
from src.inference.stage_a_pipeline import StageAVerificationPipeline


def test_stage_a_and_phase_a6_registries_and_locks() -> None:
    root = get_project_root()
    ckpt_dir = root / "checkpoints"
    reports = root / "reports"

    # Stage A frozen DGM4 candidates must remain intact
    sa_reg = json.loads((ckpt_dir / "frozen_stage_a_dgm4_candidates.json").read_text(encoding="utf-8"))
    for name, meta in sa_reg["checkpoints"].items():
        assert compute_file_sha256(root / meta["checkpoint_path"]) == meta["sha256"], f"Stage A {name} altered!"

    # Phase A6 frozen registry integrity
    a6_path = ckpt_dir / "frozen_phase_a6_candidates.json"
    if not a6_path.exists():
        pytest.skip("Phase A6 frozen registry not generated yet.")
    a6_reg = json.loads(a6_path.read_text(encoding="utf-8"))
    for name, meta in a6_reg["checkpoints"].items():
        p = root / meta["path"]
        assert p.exists(), f"Missing A6 checkpoint {name}"
        assert compute_file_sha256(p) == meta["sha256"], f"A6 {name} checksum mismatch"

    for mrel, expected_sha in a6_reg["manifest_sha256"].items():
        mp = root / mrel
        assert mp.exists(), f"Missing manifest {mrel}"
        assert compute_file_sha256(mp) == expected_sha, f"Manifest hash mismatch {mrel}"

    # Verify locked test partitions untouched
    assert json.loads((reports / "donor_disjoint_test_protocol.json").read_text(encoding="utf-8"))["test_predictions_accessed"] is False
    assert json.loads((reports / "newsclippings_metrics.json").read_text(encoding="utf-8"))["test_partition_reserved_untouched"] is True


def test_expanded_dgm4_pool_nested_and_leakage_free() -> None:
    cfg = load_config()
    mdir = Path(cfg["resolved_paths"]["manifests"])
    m20 = mdir / "dgm4_eligible_train_20k_v2.csv"
    m30 = mdir / "dgm4_eligible_train_30k_v2.csv"
    if not m30.exists():
        pytest.skip("Expanded 30k manifest missing.")

    v1 = load_frozen_manifest(mdir / "dgm4_eligible_train_v1.csv")
    df20 = load_frozen_manifest(m20)
    df30 = load_frozen_manifest(m30)

    assert len(v1) == 9779
    assert len(df20) == 20000
    assert len(df30) >= 28000
    # Strict nested subset property (v1 <= df20 <= df30, preserving balanced classes in df20)
    assert df20["sample_id"].iloc[: len(v1)].tolist() == v1["sample_id"].tolist()
    assert df30["sample_id"].iloc[: len(v1)].tolist() == v1["sample_id"].tolist()
    assert set(v1["sample_id"]) <= set(df20["sample_id"]) <= set(df30["sample_id"])

    def id_set(df: pd.DataFrame) -> set[str]:
        s = set(df["original_image_id"].astype(str))
        if "original_caption_id" in df.columns:
            s |= set(df["original_caption_id"].astype(str))
        for p in df["image_path"].astype(str):
            if (d := extract_donor_id(p)) is not None:
                s.add(d)
        s.discard("unknown")
        return s

    ids_30k = id_set(df30)
    caps_30k = {normalize_caption_for_dedup(c) for c in df30["caption"].fillna("")}
    for pf in ("dgm4_val_dgm4_v1.csv", "dgm4_test_dgm4_v1.csv", "dgm4_cal_clean_v1.csv", "newsclippings_train_v1.csv", "newsclippings_val_v1.csv", "newsclippings_cal_v1.csv", "newsclippings_test_v1.csv"):
        pdf = load_frozen_manifest(mdir / pf)
        assert ids_30k.isdisjoint(id_set(pdf)), f"ID leakage with {pf}"
        pcaps = {normalize_caption_for_dedup(c) for c in pdf["caption"].fillna("")}
        assert caps_30k.isdisjoint(pcaps), f"Caption leakage with {pf}"


def test_genimage_v2_disjoint_seen_unseen_and_old_eval() -> None:
    cfg = load_config()
    mdir = Path(cfg["resolved_paths"]["manifests"])
    req = [mdir / f"genimage_a6_{p}_v2.csv" for p in ("train", "val_seen", "val_unseen", "cal", "test_seen", "test_unseen")]
    if not all(p.exists() for p in req):
        pytest.skip("GenImage A6 v2 manifests missing.")

    old_df = load_frozen_manifest(mdir / "genimage_eval_v1.csv")
    old_shas = set(old_df["image_sha256"].astype(str))
    old_names = {Path(p).name for p in old_df["image_path"].astype(str)}

    dfs = {p.stem: load_frozen_manifest(p) for p in req}
    seen_gens = {"ADM", "BigGAN", "VQDM", "stable_diffusion_v_1_4"}
    unseen_gens = {"glide", "Midjourney", "wukong", "stable_diffusion_v_1_5"}
    assert set(dfs["genimage_a6_train_v2"]["generator_family"]) == seen_gens
    assert set(dfs["genimage_a6_val_unseen_v2"]["generator_family"]) == unseen_gens
    assert set(dfs["genimage_a6_test_unseen_v2"]["generator_family"]) == unseen_gens

    shas_by_split = {k: set(v["image_sha256"].astype(str)) for k, v in dfs.items()}
    names_by_split = {k: {Path(p).name for p in v["image_path"].astype(str)} for k, v in dfs.items()}
    keys = list(dfs.keys())
    for k in keys:
        assert shas_by_split[k].isdisjoint(old_shas), f"SHA overlap with old genimage_eval_v1 in {k}"
        assert names_by_split[k].isdisjoint(old_names), f"Filename overlap with old genimage_eval_v1 in {k}"
        assert set(dfs[k]["overall_manipulation_label"].astype(str)) == {"unknown"}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert shas_by_split[keys[i]].isdisjoint(shas_by_split[keys[j]]), f"SHA overlap {keys[i]} vs {keys[j]}"


def test_phase_a6_pipeline_preset_end_to_end() -> None:
    cfg = load_config()
    mdir = Path(cfg["resolved_paths"]["manifests"])
    nc_val = load_frozen_manifest(mdir / "newsclippings_val_v1.csv")
    gi_val = load_frozen_manifest(mdir / "genimage_a6_val_unseen_v2.csv")

    img_real = Path(cfg["resolved_paths"]["data_processed"]) / "newsclippings_subset" / str(nc_val.iloc[0]["image_path"])
    img_fake = Path(cfg["resolved_paths"]["data_processed"]) / "genimage_a6_v2" / str(gi_val[gi_val["image_origin_label"].astype(str) == "1"].iloc[0]["image_path"])
    cap_a = str(nc_val.iloc[0]["caption"])
    cap_b = str(nc_val.iloc[-1]["caption"])

    pipe = StageAVerificationPipeline(cfg=cfg, preset="phase_a6", local_files_only=True)
    o_ra = pipe.predict(img_real, cap_a, sample_id="a6_ra")
    o_rb = pipe.predict(img_real, cap_b, sample_id="a6_rb")
    o_fa = pipe.predict(img_fake, cap_a, sample_id="a6_fa")

    for o in (o_ra, o_rb, o_fa):
        assert o.verdict is None
        assert o.calibrated_confidence is None
        assert o.explanation is None
        for val in (
            o.synthetic_image_prob_raw,
            o.manipulation_prob_raw,
            o.visual_manipulation_prob_raw,
            o.textual_manipulation_prob_raw,
            o.image_text_mismatch_prob_raw,
        ):
            assert val is not None and 0.0 <= val <= 1.0
        assert all(v in {"ok", "loaded"} for v in o.model_status.values())

    # Modality separation invariants preserved under Phase A6 preset
    assert o_ra.synthetic_image_prob_raw == o_rb.synthetic_image_prob_raw
    assert o_ra.visual_manipulation_prob_raw == o_rb.visual_manipulation_prob_raw
    assert o_ra.textual_manipulation_prob_raw == o_fa.textual_manipulation_prob_raw
    assert o_fa.synthetic_image_prob_raw > o_ra.synthetic_image_prob_raw

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
