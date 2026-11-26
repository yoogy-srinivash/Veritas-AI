"""Phase A6.4: Improved feature-level and decision-level multimodal fusion on 28,408
expanded DGM4 pool combining validated global CLIP image+text embeddings and frozen
DeBERTa-v3-base representations (zero incompatible cross-space subtraction; strict OOF
group-disjointness for decision fusion).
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.config import configure_local_caches, load_config
from src.data.dataset import load_frozen_manifest
from src.data.eligibility import extract_donor_id
from src.data.embeddings import load_cached_embeddings
from src.evaluation.metrics import compute_binary_metrics, compute_category_and_subgroup_metrics
from src.models.classifiers import FeatureFusionMLP, build_fusion_features, save_fusion_checkpoint


def _train_fusion_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    seed: int,
    hidden_dims: tuple[int, ...],
    dropout: float = 0.40,
    lr: float = 5e-4,
    wd: float = 5e-3,
    max_epochs: int = 35,
    patience: int = 6,
    batch_size: int = 64,
) -> tuple[FeatureFusionMLP, StandardScaler, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)

    mdl = FeatureFusionMLP(input_dim=X_tr.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr, dtype=torch.float32)), batch_size=batch_size, shuffle=True)
    X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=device)

    best_score, best_ep, no_imp = -1.0, 0, 0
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
        met = compute_binary_metrics(y_va, probs)
        score = 0.5 * met["macro_f1"] + 0.5 * met["balanced_accuracy"]
        if score > best_score:
            best_score, best_ep, no_imp = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    dur = round(time.perf_counter() - t0, 3)
    mdl.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    mdl.eval()
    return mdl, scaler, {"best_epoch": best_ep, "train_sec": dur}


def run_improved_fusion_experiments(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_30k = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_30k_v2.csv").reset_index(drop=True)
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv").reset_index(drop=True)

    tr_sids = df_30k["sample_id"].astype(str).tolist()
    va_sids = val_df["sample_id"].astype(str).tolist()

    tr_clip = load_cached_embeddings(sorted(cache_dir.glob("dgm4_30k_v2_clip_crop_*.npz"))[0], tr_sids)
    va_clip = load_cached_embeddings(sorted(cache_dir.glob("dgm4_val_v1_clip_crop_*.npz"))[0], va_sids)

    with np.load(cache_dir / "dgm4_30k_v2_deberta_v3_base.npz", allow_pickle=False) as d:
        assert d["sample_ids"].tolist() == tr_sids
        X_tr_deb = d["embeddings"].astype(np.float32)
    with np.load(cache_dir / "dgm4_val_v1_deberta_v3_base.npz", allow_pickle=False) as d:
        assert d["sample_ids"].tolist() == va_sids
        X_va_deb = d["embeddings"].astype(np.float32)

    X_tr_img = tr_clip["image_embeds_norm"]
    X_tr_txt = tr_clip["text_embeds_norm"]
    y_tr = tr_clip["overall_labels"].astype(np.int64)
    y_tr_vis = tr_clip["visual_labels"].astype(np.int64)
    y_tr_txt = tr_clip["textual_labels"].astype(np.int64)
    groups_tr = df_30k["oof_group_id"].astype(str).to_numpy()

    X_va_img = va_clip["image_embeds_norm"]
    X_va_txt = va_clip["text_embeds_norm"]
    y_va = va_clip["overall_labels"].astype(np.int64)
    va_cats = va_clip["categories"].astype(str)

    test_df = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv")
    test_ids = set(test_df["original_image_id"].astype(str)) | {d for p in test_df["image_path"] if (d := extract_donor_id(p)) is not None}
    val_strict_mask = np.array([
        not (str(r.original_image_id) in test_ids or (extract_donor_id(str(r.image_path)) or "") in test_ids)
        for r in val_df.itertuples(index=False)
    ])

    # Build space-respecting 3,841-d joint feature vector:
    # [e_I_clip (768), e_T_clip (768), |e_I - e_T| (768), e_I * e_T (768), cos(e_I, e_T) (1), e_T_deberta (768)]
    # No direct subtraction/product across CLIP vs DeBERTa spaces.
    X_tr_clip_3073 = build_fusion_features(X_tr_img, X_tr_txt)
    X_va_clip_3073 = build_fusion_features(X_va_img, X_va_txt)
    cos_tr = X_tr_clip_3073[:, -1]
    cos_va = X_va_clip_3073[:, -1]

    X_tr_3841 = np.concatenate([X_tr_clip_3073, X_tr_deb], axis=1).astype(np.float32)
    X_va_3841 = np.concatenate([X_va_clip_3073, X_va_deb], axis=1).astype(np.float32)

    results: dict[str, Any] = {}
    comp_rows: list[dict[str, Any]] = []

    def _rec(name: str, probs: np.ndarray, tr_sec: float, inf_sec: float, n_params: int, extra: dict[str, Any] | None = None) -> None:
        m = compute_binary_metrics(y_va, probs)
        sm = compute_binary_metrics(y_va[val_strict_mask], probs[val_strict_mask])
        sub = compute_category_and_subgroup_metrics(y_va, probs, va_cats)
        results[name] = {
            "val_full": m,
            "val_donor_disjoint": sm,
            "category_metrics": sub,
            "train_sec": round(tr_sec, 3),
            "inf_sec": round(inf_sec, 4),
            "n_params": n_params,
            **(extra or {}),
        }
        comp_rows.append(
            {
                "model": name,
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "orig_recall": m["per_class"]["0_orig"]["recall"],
                "orig_fp_rate": round(1.0 - m["per_class"]["0_orig"]["recall"], 4),
                "manip_recall": m["per_class"]["1_manipulated"]["recall"],
                "donor_disjoint_macro_f1": sm["macro_f1"],
                "n_params": n_params,
                "train_sec": round(tr_sec, 3),
            }
        )

    # 1. Feature-Level Fusion: Regularized Linear LR on 3,841-d
    sgkf = StratifiedGroupKFold(n_splits=5)
    best_c, best_cv = 0.01, -1.0
    for c in (0.002, 0.005, 0.01, 0.05):
        scs = []
        for ti, vi in sgkf.split(X_tr_3841, y_tr, groups_tr):
            p = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c, random_state=42))])
            p.fit(X_tr_3841[ti], y_tr[ti])
            scs.append(compute_binary_metrics(y_tr[vi], p.predict_proba(X_tr_3841[vi])[:, 1])["macro_f1"])
        if float(np.mean(scs)) > best_cv:
            best_cv, best_c = float(np.mean(scs)), c

    t0 = time.perf_counter()
    m1_lin_3841 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=best_c, random_state=42))])
    m1_lin_3841.fit(X_tr_3841, y_tr)
    lin_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_lin_3841 = m1_lin_3841.predict_proba(X_va_3841)[:, 1]
    lin_inf = time.perf_counter() - t1
    joblib.dump(m1_lin_3841, ckpt_dir / "a6_m1_linear_3841_clip_deberta.joblib")
    _rec("A6_M1_linear_3841_clip_deberta", p_lin_3841, lin_tr, lin_inf, 3842, {"selected_C": best_c, "cv_f1": round(best_cv, 4)})

    # 2. Feature-Level Fusion: Compact Regularized MLPs on 3,841-d (3 reproducible seeds)
    mlp_specs = {
        "A6_M1_mlp_128_clip_deberta": {"hidden": (128,), "dropout": 0.45, "lr": 4e-4, "wd": 1e-2},
        "A6_M1_mlp_256_64_clip_deberta": {"hidden": (256, 64), "dropout": 0.45, "lr": 4e-4, "wd": 1e-2},
    }
    for mname, sp in mlp_specs.items():
        seed_runs = []
        best_s_f1 = -1.0
        best_b = None
        for s in (42, 123, 777):
            mdl, sc, log = _train_fusion_mlp(
                X_tr_3841, y_tr, X_va_3841, y_va, device=device, seed=s,
                hidden_dims=sp["hidden"], dropout=sp["dropout"], lr=sp["lr"], wd=sp["wd"],
            )
            X_v = sc.transform(X_va_3841).astype(np.float32)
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
        ckpt_p = ckpt_dir / f"a6_{mname}.pt"
        save_fusion_checkpoint(
            mdl,
            ckpt_p,
            metadata={
                "phase": "A6.4_clip_plus_deberta",
                "candidate": mname,
                "seed": bseed,
                "best_epoch": log["best_epoch"],
                "standardized": True,
                "scaler_mean": sc.mean_.tolist(),
                "scaler_scale": sc.scale_.tolist(),
            },
        )
        _rec(
            mname, probs, log["train_sec"], inf_s, n_params,
            {
                "seed_used": bseed,
                "multi_seed_mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in seed_runs])), 4),
                "multi_seed_std_macro_f1": round(float(np.std([r["macro_f1"] for r in seed_runs])), 4),
                "seed_runs": seed_runs,
            },
        )

    # 3. Group-Aware 5-Fold OOF Decision Fusion combining CLIP visual + CLIP text + Frozen DeBERTa textual + CLIP cosine
    n = len(df_30k)
    p_vis_oof = np.zeros(n, dtype=np.float64)
    p_img_all_oof = np.zeros(n, dtype=np.float64)
    p_txt_clip_oof = np.zeros(n, dtype=np.float64)
    p_txt_deb_oof = np.zeros(n, dtype=np.float64)

    cw_vis = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_vis)
    cwd_vis = {0: float(cw_vis[0]), 1: float(cw_vis[1])}
    cw_txt = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_txt)
    cwd_txt = {0: float(cw_txt[0]), 1: float(cw_txt[1])}

    t0 = time.perf_counter()
    for ti, vi in sgkf.split(X_tr_img, y_tr, groups_tr):
        f_vis = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=0.05, class_weight=cwd_vis, random_state=42))])
        f_vis.fit(X_tr_img[ti], y_tr_vis[ti])
        p_vis_oof[vi] = f_vis.predict_proba(X_tr_img[vi])[:, 1]

        f_img_all = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=0.05, random_state=42))])
        f_img_all.fit(X_tr_img[ti], y_tr[ti])
        p_img_all_oof[vi] = f_img_all.predict_proba(X_tr_img[vi])[:, 1]

        f_tc = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=0.01, random_state=42))])
        f_tc.fit(X_tr_txt[ti], y_tr[ti])
        p_txt_clip_oof[vi] = f_tc.predict_proba(X_tr_txt[vi])[:, 1]

        f_td = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=0.005, class_weight=cwd_txt, random_state=42))])
        f_td.fit(X_tr_deb[ti], y_tr_txt[ti])
        p_txt_deb_oof[vi] = f_td.predict_proba(X_tr_deb[vi])[:, 1]

    # Load full-train specialist predictions on val (trained on 28,408, never val!)
    m_vis = joblib.load(ckpt_dir / "a6_v2_aux_visual_lr.joblib")
    m_img_all = joblib.load(ckpt_dir / "a6_v2_b3_clip_image_lr.joblib")
    m_tc = joblib.load(ckpt_dir / "a6_v2_b2_clip_text_lr.joblib")
    m_td = joblib.load(ckpt_dir / "a6_deberta_frozen_textual_lr.joblib")

    X_oof_dec = np.column_stack([p_vis_oof, p_img_all_oof, p_txt_clip_oof, p_txt_deb_oof, cos_tr])
    X_val_dec = np.column_stack([
        m_vis.predict_proba(X_va_img)[:, 1],
        m_img_all.predict_proba(X_va_img)[:, 1],
        m_tc.predict_proba(X_va_txt)[:, 1],
        m_td.predict_proba(X_va_deb)[:, 1],
        cos_va,
    ])

    m2_v2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=0.5, random_state=42))])
    m2_v2.fit(X_oof_dec, y_tr)
    m2_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_m2_v2 = m2_v2.predict_proba(X_val_dec)[:, 1]
    m2_inf = time.perf_counter() - t1
    joblib.dump(m2_v2, ckpt_dir / "a6_m2_decision_clip_deberta_oof.joblib")
    _rec(
        "A6_M2_decision_clip_deberta_oof", p_m2_v2, m2_tr, m2_inf, 6,
        {
            "features": ["p_vis_clip", "p_img_overall_clip", "p_txt_overall_clip", "p_txt_deberta_frozen", "clip_cosine"],
            "coefficients": [round(float(x), 4) for x in m2_v2.named_steps["clf"].coef_[0]],
        },
    )

    # Also test a compact joint meta-MLP on the 5 OOF specialist signals
    meta_mlp, meta_sc, meta_log = _train_fusion_mlp(
        X_oof_dec.astype(np.float32), y_tr, X_val_dec.astype(np.float32), y_va,
        device=device, seed=42, hidden_dims=(16,), dropout=0.20, lr=1e-3, wd=1e-3, max_epochs=30,
    )
    with torch.no_grad():
        p_meta_mlp = meta_mlp.predict_proba(torch.tensor(meta_sc.transform(X_val_dec).astype(np.float32), device=device)).cpu().numpy()
    save_fusion_checkpoint(
        meta_mlp,
        ckpt_dir / "a6_m2_meta_mlp16_clip_deberta_oof.pt",
        metadata={"standardized": True, "scaler_mean": meta_sc.mean_.tolist(), "scaler_scale": meta_sc.scale_.tolist()},
    )
    _rec("A6_M2_meta_mlp16_clip_deberta_oof", p_meta_mlp, meta_log["train_sec"] + m2_tr, 0.001, sum(p.numel() for p in meta_mlp.parameters()))

    pd.DataFrame(comp_rows).to_csv(reports_dir / "a6_improved_fusion_comparison.csv", index=False, encoding="utf-8")
    with open(reports_dir / "a6_improved_fusion_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"models": results}, f, indent=2)

    return {
        k: {
            "acc": v["val_full"]["accuracy"],
            "bal_acc": v["val_full"]["balanced_accuracy"],
            "macro_f1": v["val_full"]["macro_f1"],
            "roc_auc": v["val_full"]["roc_auc"],
            "orig_recall": v["val_full"]["per_class"]["0_orig"]["recall"],
        }
        for k, v in results.items()
    }


if __name__ == "__main__":
    print("A6_FUSION_DONE:", json.dumps(run_improved_fusion_experiments(load_config())))
