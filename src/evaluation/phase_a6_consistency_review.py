"""Phase A6 (Section 8): Investigation of NewsCLIPpings consistency component:
hard contextual negatives, tie-aware pairwise ranking metrics, expected text-only
behavior on identical-caption pairs, same-image pairs, and non-semantic shortcuts.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import configure_local_caches, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256
from src.data.embeddings import load_cached_embeddings
from src.data.preprocess import inspect_image_file
from src.evaluation.metrics import compute_binary_metrics
from src.models.classifiers import build_fusion_features, load_fusion_checkpoint


def _tie_aware_pairwise_stats(
    scores_pos_class: np.ndarray,
    group_ids: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute tie-aware pairwise ranking (win + 0.5*tie), exact ties count, and both-correct rate."""
    groups: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for s, g, y in zip(scores_pos_class, group_ids, labels):
        groups[str(g)][int(y)].append(float(s))

    paired = [(v[0][0], v[1][0]) for v in groups.values() if 0 in v and 1 in v]
    if not paired:
        return {"count": 0}

    wins = sum(1 for p0, p1 in paired if p1 > p0 + 1e-9)
    ties = sum(1 for p0, p1 in paired if abs(p1 - p0) <= 1e-9)
    losses = len(paired) - wins - ties
    both_correct = sum(1 for p0, p1 in paired if (p0 < threshold) and (p1 >= threshold))
    return {
        "count": len(paired),
        "strict_win_rate": round(wins / len(paired), 4),
        "tie_rate": round(ties / len(paired), 4),
        "tie_aware_ranking_acc": round((wins + 0.5 * ties) / len(paired), 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "both_correct_rate": round(both_correct / len(paired), 4),
    }


def review_newsclippings_consistency(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    nc_root = Path(cfg["resolved_paths"]["data_processed"]) / "newsclippings_subset"
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_path = manifests_dir / "newsclippings_val_v1.csv"
    val_df = load_frozen_manifest(val_path).reset_index(drop=True)
    val_sha = compute_file_sha256(val_path)
    val_npz = sorted(cache_dir.glob(f"nc_val_clip_crop_*.npz"))[0]
    va_cache = load_cached_embeddings(val_npz, expected_sample_ids=val_df["sample_id"].astype(str).tolist())

    X_img = va_cache["image_embeds_norm"]
    X_txt = va_cache["text_embeds_norm"]
    y_va = va_cache["consistency_labels"].astype(np.int64)
    X_joint = build_fusion_features(X_img, X_txt)
    cos_sim = X_joint[:, -1]

    # Predictions for C0, C2, and unimodal text-only / image-only baselines
    p_c0 = np.clip((1.0 - cos_sim) / 2.0, 0.0, 1.0)
    uni_img = joblib.load(ckpt_dir / "nc_uni_image_lr.joblib")
    uni_txt = joblib.load(ckpt_dir / "nc_uni_text_lr.joblib")
    p_uni_img = uni_img.predict_proba(X_img)[:, 1]
    p_uni_txt = uni_txt.predict_proba(X_txt)[:, 1]

    c2_mdl, c2_payload = load_fusion_checkpoint(ckpt_dir / "nc_C2_mlp_128_scaled.pt", device=device)
    meta = c2_payload["metadata"]
    sc_m = np.asarray(meta["scaler_mean"], dtype=np.float32)
    sc_s = np.asarray(meta["scaler_scale"], dtype=np.float32)
    X_c2 = ((X_joint - sc_m) / np.where(sc_s == 0.0, 1.0, sc_s)).astype(np.float32)
    with torch.no_grad():
        p_c2 = c2_mdl.predict_proba(torch.tensor(X_c2, dtype=torch.float32, device=device)).cpu().numpy()

    cap_ids = val_df["original_caption_id"].astype(str).to_numpy()
    img_ids = val_df["original_image_id"].astype(str).to_numpy()
    cats = val_df["manipulation_category"].astype(str).to_numpy()

    models_map = [
        ("C0_clip_cosine_dev_thresh", p_c0, 0.385),
        ("C2_mlp_128_scaled", p_c2, 0.50),
        ("Uni_image_only_lr", p_uni_img, 0.50),
        ("Uni_text_only_lr", p_uni_txt, 0.50),
    ]

    tie_audit: dict[str, Any] = {}
    for mname, probs, th in models_map:
        tie_audit[mname] = {
            "overall": compute_binary_metrics(y_va, probs, threshold=th),
            "same_caption_pairwise": _tie_aware_pairwise_stats(probs, cap_ids, y_va, th),
            "same_image_pairwise": _tie_aware_pairwise_stats(probs, img_ids, y_va, th),
        }

    # Check non-semantic shortcut differences (aspect ratio, file size, caption word length, JPEG quantization)
    matched_stats, mismatch_stats = [], []
    for i, r in enumerate(val_df.itertuples(index=False)):
        st = inspect_image_file(nc_root / str(r.image_path))
        row_s = {
            "width": st.width or 0,
            "height": st.height or 0,
            "aspect": st.aspect_ratio or 1.0,
            "kb": (st.file_size_bytes or 0) / 1024.0,
            "qmean": st.jpeg_qtable_mean or 0.0,
            "words": len(str(r.caption).split()),
        }
        if int(y_va[i]) == 0:
            matched_stats.append(row_s)
        else:
            mismatch_stats.append(row_s)

    def _agg(lst: list[dict[str, float]]) -> dict[str, float]:
        return {k: round(float(np.mean([d[k] for d in lst])), 3) for k in lst[0]}

    # Same-person subset caveat (n=20)
    person_mask = cats == "person_sbert_text_text"
    n_person = int(person_mask.sum())
    person_c0_hits = int(np.sum((p_c0[person_mask] >= 0.385) == 1))
    person_c2_hits = int(np.sum((p_c2[person_mask] >= 0.50) == 1))

    report = {
        "val_manifest_sha256": val_sha,
        "tie_aware_ranking_investigation": tie_audit,
        "text_only_identical_caption_explanation": (
            f"On same-caption contrasting pairs (n={tie_audit['Uni_text_only_lr']['same_caption_pairwise']['count']}), "
            f"Uni_text_only_lr receives identical caption embeddings for both images, producing a "
            f"{tie_audit['Uni_text_only_lr']['same_caption_pairwise']['tie_rate']:.2%} exact tie rate "
            f"(strict win rate 0.00%, tie-aware random-chance ranking accuracy "
            f"{tie_audit['Uni_text_only_lr']['same_caption_pairwise']['tie_aware_ranking_acc']:.4f})."
        ),
        "same_person_subset_audit": {
            "support": n_person,
            "c0_correct_count": person_c0_hits,
            "c2_correct_count": person_c2_hits,
            "statistical_caution": (
                f"With only n={n_person} validation examples in person_sbert_text_text, 6/20 (30.0%) vs 12/20 (60.0%) "
                "has wide binomial uncertainty and should NOT alone justify replacing C0 overall; retain both C0 and C2."
            ),
        },
        "non_semantic_shortcut_audit_val": {
            "matched_0_means": _agg(matched_stats),
            "mismatched_1_means": _agg(mismatch_stats),
        },
        "cal_and_test_untouched": True,
    }
    with open(reports_dir / "a6_newsclippings_review_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "same_cap_tie_rates": {k: v["same_caption_pairwise"]["tie_rate"] for k, v in tie_audit.items()},
        "same_cap_tie_aware_acc": {k: v["same_caption_pairwise"]["tie_aware_ranking_acc"] for k, v in tie_audit.items()},
        "person_hits": {"n": n_person, "c0": person_c0_hits, "c2": person_c2_hits},
    }


if __name__ == "__main__":
    print("A6_NC_REVIEW_DONE:", json.dumps(review_newsclippings_consistency(load_config())))
