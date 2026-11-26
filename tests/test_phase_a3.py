"""Phase A3 automated verification tests: eligibility, calibration isolation, OOF integrity, and checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config
from src.data.dataset import load_frozen_manifest
from src.data.eligibility import extract_donor_id
from src.data.embeddings import load_cached_embeddings
from src.models.classifiers import build_fusion_features, load_fusion_checkpoint


def test_eligible_pool_and_calibration_isolation() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    elig_path = manifests_dir / "dgm4_eligible_train_v1.csv"
    if not elig_path.exists():
        pytest.skip("Eligible training manifest not yet generated.")

    elig_df = load_frozen_manifest(elig_path)
    cal_df = load_frozen_manifest(manifests_dir / "pilot_cal_reserved_v1.csv")
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    test_df = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv")

    assert len(elig_df) == 9779

    def id_set(df: pd.DataFrame) -> set[str]:
        s = set(df["original_image_id"].astype(str))
        for p in df["image_path"].astype(str):
            d = extract_donor_id(p)
            if d is not None:
                s.add(d)
        return s

    elig_ids = id_set(elig_df)
    cal_ids = id_set(cal_df)
    eval_ids = id_set(val_df) | id_set(test_df)

    assert len(set(elig_df["sample_id"]) & set(cal_df["sample_id"])) == 0
    assert len(set(elig_df["content_group_id"]) & set(cal_df["content_group_id"])) == 0
    assert len(elig_ids & cal_ids) == 0
    assert len(elig_ids & eval_ids) == 0


def test_full_embedding_cache_and_oof_group_disjointness() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    cache_meta_path = reports_dir / "full_embedding_cache_manifest.json"
    oof_path = reports_dir / "oof_predictions_v1.csv"
    if not cache_meta_path.exists():
        pytest.skip("Full embedding cache not yet generated.")

    elig_df = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_v1.csv")
    with open(cache_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    cache = load_cached_embeddings(meta["npz_path"], expected_sample_ids=elig_df["sample_id"].astype(str).tolist())
    assert cache["image_embeds_norm"].shape == (len(elig_df), 768)
    assert cache["text_embeds_norm"].shape == (len(elig_df), 768)
    assert np.allclose(np.linalg.norm(cache["image_embeds_norm"], axis=1), 1.0, atol=1e-3)

    if not oof_path.exists():
        pytest.skip("OOF predictions not yet generated.")
    oof_df = pd.read_csv(oof_path)
    assert len(oof_df) == len(elig_df)
    assert oof_df["sample_id"].tolist() == elig_df["sample_id"].astype(str).tolist()
    assert set(oof_df["fold"].unique().tolist()) == {0, 1, 2, 3, 4}

    # Verify zero oof_group_id overlap across any two folds
    fold_groups = {
        f: set(oof_df.loc[oof_df["fold"] == f, "oof_group_id"].astype(str))
        for f in range(5)
    }
    for a in range(5):
        for b in range(a + 1, 5):
            assert len(fold_groups[a] & fold_groups[b]) == 0


def test_main_fusion_checkpoints_reload_and_predict() -> None:
    cfg = load_config()
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    metrics_path = reports_dir / "main_metrics.json"
    if not metrics_path.exists():
        pytest.skip("Main training metrics not yet generated.")

    with open(metrics_path, "r", encoding="utf-8") as f:
        mm = json.load(f)
    sel_m1 = mm["selected_m1_candidate"]
    m1_mdl, m1_payload = load_fusion_checkpoint(ckpt_dir / f"main_{sel_m1}.pt", device="cpu")

    rng = np.random.default_rng(11)
    ie = rng.normal(size=(4, 768)).astype(np.float32)
    te = rng.normal(size=(4, 768)).astype(np.float32)
    ie /= np.linalg.norm(ie, axis=1, keepdims=True)
    te /= np.linalg.norm(te, axis=1, keepdims=True)
    Xf = build_fusion_features(ie, te)
    sc_m = m1_payload["metadata"].get("scaler_mean")
    sc_s = m1_payload["metadata"].get("scaler_scale")
    if sc_m is not None and sc_s is not None:
        Xf = (Xf - np.asarray(sc_m, dtype=np.float32)) / np.asarray(sc_s, dtype=np.float32)
    with torch.no_grad():
        probs = m1_mdl.predict_proba(torch.tensor(Xf, dtype=torch.float32))
    assert probs.shape == (4,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    m2_mdl = joblib.load(ckpt_dir / "main_m2_decision_clip.joblib")
    m2_probs = m2_mdl.predict_proba(np.array([[0.2, 0.3, 0.25], [0.8, 0.7, 0.12]]))[:, 1]
    assert m2_probs.shape == (2,)
    assert np.all((m2_probs >= 0.0) & (m2_probs <= 1.0))
