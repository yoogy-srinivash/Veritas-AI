"""Phase A6.1: Extract frozen CLIP ViT-L/14 embeddings for expanded ~28.4k DGM4 pool
(reusing all 9,779 v1 vectors) and retrain Stage A baselines & learning curves
(9,779 -> 20,000 -> 28,408) without touching any Stage A checkpoints.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256
from src.data.eligibility import extract_donor_id
from src.data.embeddings import compute_cache_key, load_cached_embeddings
from src.data.preprocess import build_multimodal_image_transform, load_rgb_image, normalize_caption
from src.evaluation.metrics import compute_binary_metrics, compute_category_and_subgroup_metrics
from src.models.classifiers import FeatureFusionMLP, build_fusion_features, save_fusion_checkpoint
from src.models.clip_backbone import FrozenCLIPBackbone


def extract_expanded_clip_embeddings(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract clip_crop CLIP ViT-L/14 embeddings for 30k v2 pool, reusing all 9,779 v1 vectors."""
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    dgm4_root = Path(cfg["resolved_paths"]["data_processed"]) / "dgm4_subset"
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)

    m30_path = manifests_dir / "dgm4_eligible_train_30k_v2.csv"
    df_30k = load_frozen_manifest(m30_path)
    m30_sha = compute_file_sha256(m30_path)
    ckey = compute_cache_key(m30_sha, cfg["models"]["clip"]["backbone_id"], "clip_crop", "l2_normalized", "fp16")
    npz_path = cache_dir / f"dgm4_30k_v2_clip_crop_{ckey}.npz"
    meta_path = cache_dir / f"dgm4_30k_v2_clip_crop_{ckey}.json"

    expected_ids = df_30k["sample_id"].astype(str).tolist()
    if npz_path.exists() and meta_path.exists():
        return load_cached_embeddings(npz_path, expected_sample_ids=expected_ids), json.loads(meta_path.read_text(encoding="utf-8"))

    # Reuse v1 eligible cache where sample_id matches
    v1_matches = sorted(cache_dir.glob("dgm4_eligible_train_v1_clip_crop_*.npz"))
    reused_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if v1_matches:
        v1_cache = load_cached_embeddings(v1_matches[0])
        for i, sid in enumerate(v1_cache["sample_ids"].tolist()):
            reused_map[sid] = (v1_cache["image_embeds_norm"][i], v1_cache["text_embeds_norm"][i])

    n = len(df_30k)
    img_all = np.zeros((n, 768), dtype=np.float32)
    txt_all = np.zeros((n, 768), dtype=np.float32)
    todo_idx: list[int] = []

    for i, sid in enumerate(expected_ids):
        if sid in reused_map:
            img_all[i], txt_all[i] = reused_map[sid]
        else:
            todo_idx.append(i)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = FrozenCLIPBackbone(
        model_id=cfg["models"]["clip"]["backbone_id"],
        device=device,
        cache_dir=root / cfg["paths"]["hf_cache"],
        use_fp16=bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True)),
        local_files_only=True,
    )
    transform = build_multimodal_image_transform("clip_crop")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    img_paths = df_30k["image_path"].astype(str).tolist()
    captions = [normalize_caption(c) for c in df_30k["caption"].tolist()]
    bs = 32

    for start in tqdm(range(0, len(todo_idx), bs), desc="CLIP_30k_new", leave=False):
        batch_idxs = todo_idx[start : start + bs]
        tensors = torch.stack([transform(load_rgb_image(dgm4_root / img_paths[i])) for i in batch_idxs])
        _, img_norm = backbone.encode_image_tensors(tensors)
        _, txt_norm = backbone.encode_texts([captions[i] for i in batch_idxs])
        img_np = img_norm.cpu().numpy()
        txt_np = txt_norm.cpu().numpy()
        for k, row_idx in enumerate(batch_idxs):
            img_all[row_idx] = img_np[k]
            txt_all[row_idx] = txt_np[k]

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        peak_alloc_mb, peak_res_mb = 0.0, 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    assert np.isfinite(img_all).all() and np.isfinite(txt_all).all()
    np.savez(
        npz_path,
        sample_ids=np.asarray(expected_ids, dtype=str),
        image_embeds_norm=img_all,
        text_embeds_norm=txt_all,
        overall_labels=df_30k["overall_manipulation_label"].astype(np.int64).to_numpy(),
        visual_labels=df_30k["visual_manipulation_label"].astype(np.int64).to_numpy(),
        textual_labels=df_30k["textual_manipulation_label"].astype(np.int64).to_numpy(),
        categories=np.asarray(df_30k["manipulation_category"].astype(str).tolist(), dtype=str),
    )
    meta = {
        "npz_path": str(npz_path),
        "npz_size_mb": round(npz_path.stat().st_size / 1e6, 2),
        "total_samples": n,
        "reused_from_v1": n - len(todo_idx),
        "newly_extracted": len(todo_idx),
        "elapsed_sec": elapsed,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return load_cached_embeddings(npz_path, expected_sample_ids=expected_ids), meta


def _select_c_group_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, c_grid: tuple[float, ...], seed: int = 42) -> tuple[float, float]:
    sgkf = StratifiedGroupKFold(n_splits=5)
    best_c, best_f1 = c_grid[0], -1.0
    for c in c_grid:
        scores = []
        for tr_i, va_i in sgkf.split(X, y, groups):
            p = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c, random_state=seed))])
            p.fit(X[tr_i], y[tr_i])
            scores.append(compute_binary_metrics(y[va_i], p.predict_proba(X[va_i])[:, 1])["macro_f1"])
        mf1 = float(np.mean(scores))
        if mf1 > best_f1:
            best_f1, best_c = mf1, c
    return best_c, round(best_f1, 4)


def _train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    seed: int,
    hidden_dims: tuple[int, ...],
    dropout: float,
    lr: float,
    wd: float,
    standardize: bool,
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = 64,
) -> tuple[FeatureFusionMLP, StandardScaler | None, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler() if standardize else None
    X_tr_p = scaler.fit_transform(X_tr).astype(np.float32) if scaler is not None else X_tr.astype(np.float32)
    X_va_p = scaler.transform(X_va).astype(np.float32) if scaler is not None else X_va.astype(np.float32)

    mdl = FeatureFusionMLP(input_dim=X_tr.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr_p), torch.tensor(y_tr, dtype=torch.float32)), batch_size=batch_size, shuffle=True)
    X_va_t = torch.tensor(X_va_p, dtype=torch.float32, device=device)

    best_f1, best_ep, no_imp = -1.0, 0, 0
    best_state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    t0 = time.perf_counter()

    for ep in range(1, max_epochs + 1):
        mdl.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(mdl(bx), by)
            loss.backward()
            opt.step()
        mdl.eval()
        with torch.no_grad():
            probs = mdl.predict_proba(X_va_t).cpu().numpy()
        f1 = compute_binary_metrics(y_va, probs)["macro_f1"]
        if f1 > best_f1:
            best_f1, best_ep, no_imp = f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    dur = round(time.perf_counter() - t0, 3)
    mdl.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    mdl.eval()
    return mdl, scaler, {"best_epoch": best_ep, "best_val_macro_f1": round(best_f1, 4), "train_sec": dur}


def run_expanded_baselines(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_cache, extract_meta = extract_expanded_clip_embeddings(cfg)
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv").reset_index(drop=True)
    val_npz = sorted(cache_dir.glob("dgm4_val_v1_clip_crop_*.npz"))[0]
    va_cache = load_cached_embeddings(val_npz, expected_sample_ids=val_df["sample_id"].astype(str).tolist())

    df_30k = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_30k_v2.csv").reset_index(drop=True)
    df_20k = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_20k_v2.csv").reset_index(drop=True)
    n_v1 = 9779
    n_20k = len(df_20k)
    n_30k = len(df_30k)

    # Strict donor-disjoint validation mask (preserving A3 protocol)
    test_df = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv")
    test_ids = set(test_df["original_image_id"].astype(str)) | {d for p in test_df["image_path"] if (d := extract_donor_id(p)) is not None}
    val_strict_mask = np.array([
        not (str(r.original_image_id) in test_ids or (extract_donor_id(str(r.image_path)) or "") in test_ids)
        for r in val_df.itertuples(index=False)
    ])

    X_img_all = tr_cache["image_embeds_norm"]
    X_txt_all = tr_cache["text_embeds_norm"]
    y_all = tr_cache["overall_labels"].astype(np.int64)
    y_vis_all = tr_cache["visual_labels"].astype(np.int64)
    y_txt_all = tr_cache["textual_labels"].astype(np.int64)
    groups_all = df_30k["oof_group_id"].astype(str).to_numpy()
    caps_all = [normalize_caption(c) for c in df_30k["caption"].tolist()]

    X_va_img = va_cache["image_embeds_norm"]
    X_va_txt = va_cache["text_embeds_norm"]
    y_va = va_cache["overall_labels"].astype(np.int64)
    y_va_vis = va_cache["visual_labels"].astype(np.int64)
    y_va_txt = va_cache["textual_labels"].astype(np.int64)
    va_cats = va_cache["categories"].astype(str)
    va_caps = [normalize_caption(c) for c in val_df["caption"].tolist()]

    X_joint_all = build_fusion_features(X_img_all, X_txt_all)
    X_va_joint = build_fusion_features(X_va_img, X_va_txt)
    cos_all = X_joint_all[:, -1]
    cos_va = X_va_joint[:, -1]

    # 1. Nested learning curves across 9,779 -> 20,000 -> 28,408 (fair identical architecture!)
    lc_rows: list[dict[str, Any]] = []
    stage_a_comp = pd.read_csv(reports_dir / "main_model_comparison.csv")
    stage_a_map = stage_a_comp.set_index("model").to_dict(orient="index")

    for sub_tag, sub_n in [("20000", n_20k), (str(n_30k), n_30k)]:
        Xi, Xt, Xj = X_img_all[:sub_n], X_txt_all[:sub_n], X_joint_all[:sub_n]
        y_s, g_s, c_s = y_all[:sub_n], groups_all[:sub_n], caps_all[:sub_n]

        # B1 TF-IDF
        t0 = time.perf_counter()
        b1 = Pipeline([("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True)), ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42))])
        b1.fit(c_s, y_s)
        p_b1 = b1.predict_proba(va_caps)[:, 1]
        m_b1 = compute_binary_metrics(y_va, p_b1)
        lc_rows.append({"train_size": sub_n, "model": "B1_tfidf_lr", "train_sec": round(time.perf_counter() - t0, 2), **m_b1})

        # B2 CLIP Text LR
        c_b2, _ = _select_c_group_cv(Xt, y_s, g_s, (0.01, 0.05, 0.1, 0.5))
        t0 = time.perf_counter()
        b2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_b2, random_state=42))])
        b2.fit(Xt, y_s)
        p_b2 = b2.predict_proba(X_va_txt)[:, 1]
        m_b2 = compute_binary_metrics(y_va, p_b2)
        lc_rows.append({"train_size": sub_n, "model": "B2_clip_text_lr", "train_sec": round(time.perf_counter() - t0, 2), **m_b2})

        # B3 CLIP Image LR
        c_b3, _ = _select_c_group_cv(Xi, y_s, g_s, (0.01, 0.05, 0.1, 0.5))
        t0 = time.perf_counter()
        b3 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_b3, random_state=42))])
        b3.fit(Xi, y_s)
        p_b3 = b3.predict_proba(X_va_img)[:, 1]
        m_b3 = compute_binary_metrics(y_va, p_b3)
        lc_rows.append({"train_size": sub_n, "model": "B3_clip_image_lr", "train_sec": round(time.perf_counter() - t0, 2), **m_b3})

        # M1_reg_128_32_scaled & M1_ref_256_64_unscaled
        for mname, hdims, dp, lr, wd, std in [
            ("M1_ref_256_64_unscaled", (256, 64), 0.25, 1e-3, 1e-4, False),
            ("M1_reg_128_32_scaled", (128, 32), 0.40, 5e-4, 5e-3, True),
            ("M1_single_128_scaled", (128,), 0.40, 5e-4, 5e-3, True),
        ]:
            mdl, sc, log = _train_mlp(Xj, y_s, X_va_joint, y_va, device=device, seed=42, hidden_dims=hdims, dropout=dp, lr=lr, wd=wd, standardize=std)
            X_v = sc.transform(X_va_joint).astype(np.float32) if sc is not None else X_va_joint
            with torch.no_grad():
                pm = mdl.predict_proba(torch.tensor(X_v, dtype=torch.float32, device=device)).cpu().numpy()
            mm = compute_binary_metrics(y_va, pm)
            lc_rows.append({"train_size": sub_n, "model": mname, "train_sec": log["train_sec"], **mm})

    # Prepend v1 (9,779) exact Stage A metrics for learning-curve continuity
    for mname in ("B1_tfidf_lr", "B2_clip_text_lr", "B3_clip_image_lr", "M1_ref_256_64_unscaled", "M1_reg_128_32_scaled", "M1_single_128_scaled"):
        s = stage_a_map[mname]
        lc_rows.insert(0, {
            "train_size": n_v1,
            "model": mname,
            "train_sec": s["train_sec"],
            "accuracy": s["accuracy"],
            "balanced_accuracy": s["balanced_accuracy"],
            "macro_f1": s["macro_f1"],
            "roc_auc": s["roc_auc"],
            "pr_auc": s["pr_auc"],
            "per_class": {"0_orig": {"recall": s["orig_recall"]}, "1_manipulated": {"recall": s["manip_recall"]}},
        })

    # 2. Full 28,408 training, saving versioned v2 checkpoints & detailed metrics
    full_models: dict[str, Any] = {}

    def _rec(name: str, probs: np.ndarray, target_y: np.ndarray, tr_sec: float, inf_sec: float, n_params: int, extra: dict[str, Any] | None = None) -> None:
        m = compute_binary_metrics(target_y, probs)
        strict_m = compute_binary_metrics(target_y[val_strict_mask], probs[val_strict_mask]) if len(target_y) == len(val_df) else {}
        sub = compute_category_and_subgroup_metrics(target_y, probs, va_cats) if len(target_y) == len(val_df) else {}
        full_models[name] = {
            "val_full": m,
            "val_donor_disjoint": strict_m,
            "category_metrics": sub,
            "train_sec": round(tr_sec, 3),
            "inf_sec": round(inf_sec, 4),
            "n_params": n_params,
            **(extra or {}),
        }

    # Unimodal B1/B2/B3 on 28,408
    t0 = time.perf_counter()
    b1_pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True)), ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42))])
    b1_pipe.fit(caps_all, y_all)
    b1_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_b1 = b1_pipe.predict_proba(va_caps)[:, 1]
    b1_inf = time.perf_counter() - t1
    joblib.dump(b1_pipe, ckpt_dir / "a6_v2_b1_tfidf_lr.joblib")
    _rec("v2_B1_tfidf_lr", p_b1, y_va, b1_tr, b1_inf, int(b1_pipe.named_steps["clf"].coef_.size + 1))

    c_b2, cv_b2 = _select_c_group_cv(X_txt_all, y_all, groups_all, (0.01, 0.05, 0.1, 0.5))
    t0 = time.perf_counter()
    b2_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_b2, random_state=42))])
    b2_pipe.fit(X_txt_all, y_all)
    b2_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_b2 = b2_pipe.predict_proba(X_va_txt)[:, 1]
    b2_inf = time.perf_counter() - t1
    joblib.dump(b2_pipe, ckpt_dir / "a6_v2_b2_clip_text_lr.joblib")
    _rec("v2_B2_clip_text_lr", p_b2, y_va, b2_tr, b2_inf, 769, {"selected_C": c_b2, "group_cv_macro_f1": cv_b2})

    c_b3, cv_b3 = _select_c_group_cv(X_img_all, y_all, groups_all, (0.01, 0.05, 0.1, 0.5))
    t0 = time.perf_counter()
    b3_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_b3, random_state=42))])
    b3_pipe.fit(X_img_all, y_all)
    b3_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_b3 = b3_pipe.predict_proba(X_va_img)[:, 1]
    b3_inf = time.perf_counter() - t1
    joblib.dump(b3_pipe, ckpt_dir / "a6_v2_b3_clip_image_lr.joblib")
    _rec("v2_B3_clip_image_lr", p_b3, y_va, b3_tr, b3_inf, 769, {"selected_C": c_b3, "group_cv_macro_f1": cv_b3})

    # Auxiliary Visual & Textual heads (train-only class weights!)
    aux_weights: dict[str, Any] = {}
    for aname, y_t, y_v, Xt, Xv, ck in [
        ("v2_aux_visual_lr", y_vis_all, y_va_vis, X_img_all, X_va_img, "a6_v2_aux_visual_lr.joblib"),
        ("v2_aux_textual_lr", y_txt_all, y_va_txt, X_txt_all, X_va_txt, "a6_v2_aux_textual_lr.joblib"),
    ]:
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_t)
        cwd = {0: float(cw[0]), 1: float(cw[1])}
        c_aux, cv_aux = _select_c_group_cv(Xt, y_t, groups_all, (0.01, 0.05, 0.1, 0.5))
        t0 = time.perf_counter()
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_aux, class_weight=cwd, random_state=42))])
        pipe.fit(Xt, y_t)
        tr_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = pipe.predict_proba(Xv)[:, 1]
        inf_s = time.perf_counter() - t1
        joblib.dump(pipe, ckpt_dir / ck)
        aux_weights[aname] = {str(k): round(v, 4) for k, v in cwd.items()}
        full_models[aname] = {
            "target": "visual_labels" if "visual" in aname else "textual_labels",
            "val_full": compute_binary_metrics(y_v, probs),
            "train_class_weights": aux_weights[aname],
            "selected_C": c_aux,
            "group_cv_macro_f1": cv_aux,
            "train_sec": round(tr_s, 3),
            "inf_sec": round(inf_s, 4),
            "n_params": 769,
        }

    # Feature-level M1 linear & MLPs on 28,408
    c_mlin, cv_mlin = _select_c_group_cv(X_joint_all, y_all, groups_all, (0.005, 0.01, 0.05, 0.1))
    t0 = time.perf_counter()
    mlin = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_mlin, random_state=42))])
    mlin.fit(X_joint_all, y_all)
    ml_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_mlin = mlin.predict_proba(X_va_joint)[:, 1]
    ml_inf = time.perf_counter() - t1
    joblib.dump(mlin, ckpt_dir / "a6_v2_m1_linear_3073.joblib")
    _rec("v2_M1_linear_3073", p_mlin, y_va, ml_tr, ml_inf, 3074, {"selected_C": c_mlin, "group_cv_macro_f1": cv_mlin})

    mlp_specs = {
        "v2_M1_ref_256_64_unscaled": {"hidden": (256, 64), "dropout": 0.25, "lr": 1e-3, "wd": 1e-4, "std": False, "seeds": (42,)},
        "v2_M1_reg_128_32_scaled": {"hidden": (128, 32), "dropout": 0.40, "lr": 5e-4, "wd": 5e-3, "std": True, "seeds": (42, 123, 777)},
        "v2_M1_single_128_scaled": {"hidden": (128,), "dropout": 0.40, "lr": 5e-4, "wd": 5e-3, "std": True, "seeds": (42, 123, 777)},
    }
    for mname, sp in mlp_specs.items():
        seed_runs = []
        best_s_f1 = -1.0
        best_b = None
        for s in sp["seeds"]:
            mdl, sc, log = _train_mlp(
                X_joint_all, y_all, X_va_joint, y_va, device=device, seed=s,
                hidden_dims=sp["hidden"], dropout=sp["dropout"], lr=sp["lr"], wd=sp["wd"], standardize=sp["std"],
            )
            X_v = sc.transform(X_va_joint).astype(np.float32) if sc is not None else X_va_joint
            t1 = time.perf_counter()
            with torch.no_grad():
                pm = mdl.predict_proba(torch.tensor(X_v, dtype=torch.float32, device=device)).cpu().numpy()
            inf_s = time.perf_counter() - t1
            met = compute_binary_metrics(y_va, pm)
            seed_runs.append({"seed": s, **met, **log})
            if met["macro_f1"] > best_s_f1:
                best_s_f1 = met["macro_f1"]
                best_b = (mdl, sc, pm, log, s, inf_s)
        assert best_b is not None
        mdl, sc, probs, log, bseed, inf_s = best_b
        n_params = sum(p.numel() for p in mdl.parameters())
        ckpt_file = ckpt_dir / f"a6_{mname}.pt"
        save_fusion_checkpoint(
            mdl,
            ckpt_file,
            metadata={
                "phase": "A6_expanded_28408",
                "candidate": mname,
                "seed": bseed,
                "best_epoch": log["best_epoch"],
                "standardized": sp["std"],
                "scaler_mean": sc.mean_.tolist() if sc is not None else None,
                "scaler_scale": sc.scale_.tolist() if sc is not None else None,
            },
        )
        _rec(
            mname, probs, y_va, log["train_sec"], inf_s, n_params,
            {
                "seed_used": bseed,
                "multi_seed_mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in seed_runs])), 4),
                "multi_seed_std_macro_f1": round(float(np.std([r["macro_f1"] for r in seed_runs])), 4),
                "seed_runs": seed_runs,
            },
        )

    # 3. 5-fold group-aware OOF Decision Fusion on 28,408
    sgkf = StratifiedGroupKFold(n_splits=5)
    p_img_oof = np.zeros(n_30k, dtype=np.float64)
    p_txt_oof = np.zeros(n_30k, dtype=np.float64)
    t0 = time.perf_counter()
    for tr_i, va_i in sgkf.split(X_img_all, y_all, groups_all):
        fi = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_b3, random_state=42))])
        fi.fit(X_img_all[tr_i], y_all[tr_i])
        p_img_oof[va_i] = fi.predict_proba(X_img_all[va_i])[:, 1]

        ft = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_b2, random_state=42))])
        ft.fit(X_txt_all[tr_i], y_all[tr_i])
        p_txt_oof[va_i] = ft.predict_proba(X_txt_all[va_i])[:, 1]

    X_oof_dec = np.column_stack([p_img_oof, p_txt_oof, cos_all])
    X_val_dec = np.column_stack([p_b3, p_b2, cos_va])
    m2_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=1.0, random_state=42))])
    m2_pipe.fit(X_oof_dec, y_all)
    m2_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_m2 = m2_pipe.predict_proba(X_val_dec)[:, 1]
    m2_inf = time.perf_counter() - t1
    joblib.dump(m2_pipe, ckpt_dir / "a6_v2_m2_decision_clip.joblib")
    _rec(
        "v2_M2_decision_clip", p_m2, y_va, m2_tr, m2_inf, 4,
        {"features": ["p_img", "p_txt", "clip_cosine"], "coefficients": [round(float(x), 4) for x in m2_pipe.named_steps["clf"].coef_[0]]},
    )

    pd.DataFrame({
        "sample_id": df_30k["sample_id"],
        "oof_group_id": groups_all,
        "p_img_oof": np.round(p_img_oof, 6),
        "p_txt_oof": np.round(p_txt_oof, 6),
        "clip_cosine": np.round(cos_all, 6),
    }).to_csv(reports_dir / "oof_predictions_30k_v2.csv", index=False, encoding="utf-8")

    # Save tabular learning curve + full comparison
    lc_clean = [
        {
            "train_size": r["train_size"],
            "model": r["model"],
            "accuracy": r["accuracy"],
            "balanced_accuracy": r["balanced_accuracy"],
            "macro_f1": r["macro_f1"],
            "roc_auc": r["roc_auc"],
            "pr_auc": r["pr_auc"],
            "orig_recall": r["per_class"]["0_orig"]["recall"],
            "manip_recall": r["per_class"]["1_manipulated"]["recall"],
            "train_sec": r["train_sec"],
        }
        for r in lc_rows
    ]
    pd.DataFrame(lc_clean).to_csv(reports_dir / "a6_expanded_learning_curve.csv", index=False, encoding="utf-8")

    out_payload = {
        "extract_meta": extract_meta,
        "learning_curve": lc_clean,
        "models_28k": full_models,
    }
    with open(reports_dir / "a6_expanded_baselines_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    return {
        "n_30k": n_30k,
        "extract_meta": extract_meta,
        "summary_v2": {
            k: {
                "acc": v["val_full"]["accuracy"],
                "bal_acc": v["val_full"]["balanced_accuracy"],
                "macro_f1": v["val_full"]["macro_f1"],
                "roc_auc": v["val_full"]["roc_auc"],
            }
            for k, v in full_models.items()
        },
    }


if __name__ == "__main__":
    print("A6_EXPANDED_BASELINES_DONE:", json.dumps(run_expanded_baselines(load_config())))
