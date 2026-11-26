"""Phase A3 Main Training: full-data unimodal baselines, regularized M1 feature fusion,
5-fold group-aware OOF M2 decision fusion, and learning curves (2.5k vs 5k vs 9.8k).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.data.dataset import load_frozen_manifest
from src.data.embeddings import load_cached_embeddings
from src.data.preprocess import bbox_center_crop_retention, inspect_image_file, normalize_caption
from src.evaluation.metrics import compute_binary_metrics, compute_category_and_subgroup_metrics
from src.models.classifiers import FeatureFusionMLP, build_fusion_features, save_fusion_checkpoint


def _select_best_c_group_cv(
    X: np.ndarray | list[str],
    y: np.ndarray,
    groups: np.ndarray,
    c_grid: tuple[float, ...],
    is_text_tfidf: bool = False,
    seed: int = 42,
) -> tuple[float, dict[str, float]]:
    """Select LogisticRegression C strictly via 5-fold StratifiedGroupKFold on eligible training data."""
    cv = StratifiedGroupKFold(n_splits=5)
    scores: dict[str, float] = {}
    for c_val in c_grid:
        fold_f1s = []
        for tr_idx, va_idx in cv.split(np.zeros(len(y)), y, groups):
            if is_text_tfidf:
                assert isinstance(X, list)
                pipe = Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True)),
                        ("clf", LogisticRegression(max_iter=1000, C=c_val, random_state=seed)),
                    ]
                )
                X_tr = [X[i] for i in tr_idx]
                X_va = [X[i] for i in va_idx]
            else:
                assert isinstance(X, np.ndarray)
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=1000, C=c_val, random_state=seed)),
                    ]
                )
                X_tr = X[tr_idx]
                X_va = X[va_idx]
            pipe.fit(X_tr, y[tr_idx])
            preds = pipe.predict(X_va)
            fold_f1s.append(float(f1_score(y[va_idx], preds, average="macro", zero_division=0)))
        scores[str(c_val)] = round(float(np.mean(fold_f1s)), 4)

    best_c = max(c_grid, key=lambda c: scores[str(c)])
    return float(best_c), scores


def _train_mlp_candidate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    seed: int = 42,
    hidden_dims: tuple[int, ...] = (128, 32),
    dropout: float = 0.4,
    lr: float = 5e-4,
    weight_decay: float = 5e-3,
    max_epochs: int = 45,
    patience: int = 8,
    batch_size: int = 64,
    standardize: bool = True,
) -> tuple[FeatureFusionMLP, StandardScaler | None, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler: StandardScaler | None = None
    if standardize:
        scaler = StandardScaler()
        X_tr_proc = scaler.fit_transform(X_train).astype(np.float32)
        X_va_proc = scaler.transform(X_val).astype(np.float32)
    else:
        X_tr_proc = X_train.astype(np.float32)
        X_va_proc = X_val.astype(np.float32)

    model = FeatureFusionMLP(
        input_dim=X_tr_proc.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    train_ds = TensorDataset(
        torch.tensor(X_tr_proc, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    X_val_t = torch.tensor(X_va_proc, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(bx)
        tr_loss = tr_loss_sum / len(X_tr_proc)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_preds = (val_probs >= 0.5).astype(np.int64)
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": round(val_f1, 4),
            }
        )

        if val_f1 > best_score:
            best_score = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_sec = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, scaler, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_score, 4),
        "epochs_run": len(history),
        "train_duration_sec": round(train_sec, 3),
        "history": history,
    }


def _compute_val_crop_retentions(cfg: dict[str, Any], val_df: pd.DataFrame) -> np.ndarray:
    raw_val_json = Path(cfg["resolved_paths"]["data_raw"]) / "dgm4" / "metadata" / "val.json"
    with open(raw_val_json, "r", encoding="utf-8") as f:
        bbox_by_id = {str(it["id"]): it.get("fake_image_box") or [] for it in json.load(f)}

    from src.config import get_project_root
    root = get_project_root()
    with open(Path(cfg["resolved_paths"]["manifests"]) / "manifest_metadata_v1.json", "r", encoding="utf-8") as f:
        img_root = root / json.load(f)["image_root_relative"]

    rets = []
    for _, row in val_df.iterrows():
        fbox = bbox_by_id.get(str(row["original_image_id"]), [])
        if len(fbox) != 4:
            rets.append(1.0)
            continue
        st = inspect_image_file(img_root / str(row["image_path"]))
        rets.append(bbox_center_crop_retention(fbox, st.width or 0, st.height or 0))
    return np.asarray(rets, dtype=np.float64)


def _plot_main_curves(logs: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for name, log in logs.items():
        hist = log["history"]
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_loss"] for h in hist], linestyle="--", alpha=0.65, label=f"{name} train")
        axes[0].plot(ep, [h["val_loss"] for h in hist], label=f"{name} val")
        axes[1].plot(ep, [h["val_macro_f1"] for h in hist], marker="o", markersize=3, label=name)
    axes[0].set_title("Phase A3 M1 Candidates: Train vs Val BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=7)
    axes[1].set_title("Phase A3 M1 Candidates: Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(val_probs_by_model: dict[str, np.ndarray], y_val: np.ndarray, out_path: Path) -> None:
    keys = ["B1_tfidf_lr", "B2_clip_text_lr", "B3_clip_image_lr", "M1_best", "M2_decision_clip"]
    avail = [k for k in keys if k in val_probs_by_model]
    fig, axes = plt.subplots(1, len(avail), figsize=(3.4 * len(avail), 3.3))
    if len(avail) == 1:
        axes = [axes]
    for ax, name in zip(axes, avail):
        cm = np.asarray(compute_binary_metrics(y_val, val_probs_by_model[name])["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=9)
        ax.set_xticks([0, 1], labels=["orig", "manip"])
        ax.set_yticks([0, 1], labels=["orig", "manip"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_learning_curve(lc_rows: list[dict[str, Any]], out_path: Path) -> None:
    df = pd.DataFrame(lc_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for model_name, grp in df.groupby("model"):
        grp = grp.sort_values("train_size")
        axes[0].plot(grp["train_size"], grp["macro_f1"], marker="o", label=model_name)
        axes[1].plot(grp["train_size"], grp["orig_recall"], marker="s", label=model_name)
    axes[0].set_title("Learning Curve: Validation Macro F1 vs Train Size")
    axes[0].set_xlabel("Eligible Training Samples")
    axes[0].set_ylabel("Macro F1")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Learning Curve: Pristine (orig) Recall vs Train Size")
    axes[1].set_xlabel("Eligible Training Samples")
    axes[1].set_ylabel("Pristine Recall")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_main_training(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Phase A3 unimodal baselines, M1 candidates, 5-fold OOF M2 decision fusion, and learning curves."""
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Verify calibration isolation report exists
    with open(reports_dir / "calibration_isolation_report.json", "r", encoding="utf-8") as f:
        cal_iso = json.load(f)
    assert cal_iso["isolation_verified"] is True

    with open(reports_dir / "full_embedding_cache_manifest.json", "r", encoding="utf-8") as f:
        full_cache_meta = json.load(f)
    with open(reports_dir / "donor_overlap_audit.json", "r", encoding="utf-8") as f:
        donor_audit = json.load(f)

    elig_df = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_v1.csv")
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")

    tr_cache = load_cached_embeddings(full_cache_meta["npz_path"], expected_sample_ids=elig_df["sample_id"].astype(str).tolist())
    va_cache = load_cached_embeddings(full_cache_meta["val_cache_reused"], expected_sample_ids=val_df["sample_id"].astype(str).tolist())

    X_tr_img = tr_cache["image_embeds_norm"]
    X_tr_txt = tr_cache["text_embeds_norm"]
    y_tr = tr_cache["overall_labels"]
    oof_groups = tr_cache["oof_group_ids"]
    tr_caps = [normalize_caption(c) for c in elig_df["caption"].tolist()]

    X_va_img = va_cache["image_embeds_norm"]
    X_va_txt = va_cache["text_embeds_norm"]
    y_va = va_cache["overall_labels"]
    va_cats = va_cache["categories"]
    va_caps = [normalize_caption(c) for c in val_df["caption"].tolist()]
    va_retentions = _compute_val_crop_retentions(cfg, val_df)

    shared_vt_donors = set(donor_audit["val_vs_test_donor_audit"]["shared_donor_ids"])
    from src.data.eligibility import extract_donor_id
    val_donor_disjoint_mask = np.asarray(
        [(extract_donor_id(p) not in shared_vt_donors) for p in val_df["image_path"].astype(str)],
        dtype=bool,
    )

    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_results: dict[str, dict[str, Any]] = {}
    val_probs_store: dict[str, np.ndarray] = {}

    def record(name: str, probs: np.ndarray, tr_sec: float, inf_sec: float, extra: dict[str, Any] | None = None) -> None:
        val_probs_store[name] = probs
        ov_full = compute_binary_metrics(y_va, probs)
        ov_disj = compute_binary_metrics(y_va[val_donor_disjoint_mask], probs[val_donor_disjoint_mask])
        cat_sub = compute_category_and_subgroup_metrics(y_va, probs, va_cats, crop_retentions=va_retentions)
        model_results[name] = {
            "overall": ov_full,
            "overall_donor_disjoint": ov_disj,
            "by_category": cat_sub["by_category"],
            "subgroups": cat_sub["subgroups"],
            "train_duration_sec": round(tr_sec, 4),
            "inference_duration_sec": round(inf_sec, 4),
            **(extra or {}),
        }

    # --- 1. Controls ---
    maj_tr = int(Counter(y_tr.tolist()).most_common(1)[0][0])
    record("B0_train_majority", np.full(len(y_va), float(maj_tr)), 0.0, 0.0)
    record("B0_uniform_random", rng.uniform(0.0, 1.0, size=len(y_va)), 0.0, 0.0)
    maj_va = int(Counter(y_va.tolist()).most_common(1)[0][0])
    record("B0_val_majority_reference", np.full(len(y_va), float(maj_va)), 0.0, 0.0)

    # --- 2. Full-data Unimodal Baselines (C tuned strictly via 5-fold group CV on eligible_train) ---
    best_c_b1, b1_cv = _select_best_c_group_cv(tr_caps, y_tr, oof_groups, (0.1, 0.5, 1.0, 2.0), is_text_tfidf=True, seed=seed)
    t0 = time.perf_counter()
    b1_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000, C=best_c_b1, random_state=seed)),
    ])
    b1_pipe.fit(tr_caps, y_tr)
    b1_tr_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    b1_val_probs = b1_pipe.predict_proba(va_caps)[:, 1]
    b1_inf_sec = time.perf_counter() - t1
    joblib.dump(b1_pipe, ckpt_dir / "main_b1_tfidf_lr.joblib")
    record("B1_tfidf_lr", b1_val_probs, b1_tr_sec, b1_inf_sec, {"selected_C": best_c_b1, "group_cv_macro_f1": b1_cv})

    best_c_b2, b2_cv = _select_best_c_group_cv(X_tr_txt, y_tr, oof_groups, (0.01, 0.05, 0.1, 0.5, 1.0), is_text_tfidf=False, seed=seed)
    t0 = time.perf_counter()
    b2_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=best_c_b2, random_state=seed))])
    b2_pipe.fit(X_tr_txt, y_tr)
    b2_tr_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    b2_val_probs = b2_pipe.predict_proba(X_va_txt)[:, 1]
    b2_inf_sec = time.perf_counter() - t1
    joblib.dump(b2_pipe, ckpt_dir / "main_b2_clip_text_lr.joblib")
    record("B2_clip_text_lr", b2_val_probs, b2_tr_sec, b2_inf_sec, {"selected_C": best_c_b2, "group_cv_macro_f1": b2_cv})

    best_c_b3, b3_cv = _select_best_c_group_cv(X_tr_img, y_tr, oof_groups, (0.01, 0.05, 0.1, 0.5, 1.0), is_text_tfidf=False, seed=seed)
    t0 = time.perf_counter()
    b3_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=best_c_b3, random_state=seed))])
    b3_pipe.fit(X_tr_img, y_tr)
    b3_tr_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    b3_val_probs = b3_pipe.predict_proba(X_va_img)[:, 1]
    b3_inf_sec = time.perf_counter() - t1
    joblib.dump(b3_pipe, ckpt_dir / "main_b3_clip_image_lr.joblib")
    record("B3_clip_image_lr", b3_val_probs, b3_tr_sec, b3_inf_sec, {"selected_C": best_c_b3, "group_cv_macro_f1": b3_cv})

    # --- Auxiliary task-specific linear heads ---
    aux_tasks: dict[str, Any] = {}
    for task_name, col, X_t, X_v in [
        ("aux_visual_lr", "visual_labels", X_tr_img, X_va_img),
        ("aux_textual_lr", "textual_labels", X_tr_txt, X_va_txt),
    ]:
        yt = tr_cache[col]
        yv = va_cache[col]
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=yt)
        cw_dict = {0: float(cw[0]), 1: float(cw[1])}
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=0.1, class_weight=cw_dict, random_state=seed))])
        pipe.fit(X_t, yt)
        probs = pipe.predict_proba(X_v)[:, 1]
        joblib.dump(pipe, ckpt_dir / f"main_{task_name}.joblib")
        aux_tasks[task_name] = {
            "target": col,
            "train_class_weights": {str(k): round(v, 4) for k, v in cw_dict.items()},
            "overall": compute_binary_metrics(yv, probs),
        }

    # --- 3. Feature-Level Fusion (M1 focused alternatives) ---
    X_tr_joint = build_fusion_features(X_tr_img, X_tr_txt)
    X_va_joint = build_fusion_features(X_va_img, X_va_txt)

    # M1 Linear 3073 baseline (train-standardized LogisticRegression)
    best_c_m1lin, m1lin_cv = _select_best_c_group_cv(X_tr_joint, y_tr, oof_groups, (0.005, 0.01, 0.05, 0.1), is_text_tfidf=False, seed=seed)
    t0 = time.perf_counter()
    m1_lin = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=best_c_m1lin, random_state=seed))])
    m1_lin.fit(X_tr_joint, y_tr)
    m1l_tr_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    m1l_probs = m1_lin.predict_proba(X_va_joint)[:, 1]
    m1l_inf_sec = time.perf_counter() - t1
    joblib.dump(m1_lin, ckpt_dir / "main_m1_linear_3073.joblib")
    record("M1_linear_3073", m1l_probs, m1l_tr_sec, m1l_inf_sec, {"selected_C": best_c_m1lin, "group_cv_macro_f1": m1lin_cv})

    # M1 MLP configurations
    mlp_specs = {
        "M1_ref_256_64_unscaled": {"hidden": (256, 64), "dropout": 0.25, "lr": 1e-3, "wd": 1e-4, "std": False, "seeds": (42,)},
        "M1_reg_128_32_scaled": {"hidden": (128, 32), "dropout": 0.40, "lr": 5e-4, "wd": 5e-3, "std": True, "seeds": (42, 123, 777)},
        "M1_single_128_scaled": {"hidden": (128,), "dropout": 0.40, "lr": 5e-4, "wd": 5e-3, "std": True, "seeds": (42, 123, 777)},
        "M1_reg_256_64_scaled": {"hidden": (256, 64), "dropout": 0.45, "lr": 3e-4, "wd": 1e-2, "std": True, "seeds": (42, 123, 777)},
    }

    m1_logs: dict[str, Any] = {}
    m1_seed_summaries: dict[str, Any] = {}
    best_m1_name = ""
    best_m1_f1 = -1.0
    best_m1_bundle: dict[str, Any] = {}

    for cname, spec in mlp_specs.items():
        seed_metrics = []
        best_seed_model = None
        best_seed_scaler = None
        best_seed_probs = None
        best_seed_log = None
        best_seed_f1 = -1.0
        best_seed_val = 42

        for s in spec["seeds"]:
            mdl, sc, log = _train_mlp_candidate(
                X_tr_joint, y_tr, X_va_joint, y_va,
                device=device, seed=s,
                hidden_dims=spec["hidden"], dropout=spec["dropout"],
                lr=spec["lr"], weight_decay=spec["wd"],
                standardize=spec["std"],
            )
            X_va_in = sc.transform(X_va_joint).astype(np.float32) if sc is not None else X_va_joint
            t_inf = time.perf_counter()
            with torch.no_grad():
                probs = mdl.predict_proba(torch.tensor(X_va_in, dtype=torch.float32, device=device)).cpu().numpy()
            inf_sec = time.perf_counter() - t_inf
            met = compute_binary_metrics(y_va, probs)
            seed_metrics.append({"seed": s, **met, "best_epoch": log["best_epoch"], "train_sec": log["train_duration_sec"]})
            if met["macro_f1"] > best_seed_f1:
                best_seed_f1 = met["macro_f1"]
                best_seed_model = mdl
                best_seed_scaler = sc
                best_seed_probs = probs
                best_seed_log = log
                best_seed_val = s

        assert best_seed_model is not None and best_seed_probs is not None and best_seed_log is not None
        mean_f1 = round(float(np.mean([m["macro_f1"] for m in seed_metrics])), 4)
        std_f1 = round(float(np.std([m["macro_f1"] for m in seed_metrics])), 4)
        mean_acc = round(float(np.mean([m["accuracy"] for m in seed_metrics])), 4)
        mean_orig_r = round(float(np.mean([m["per_class"]["0_orig"]["recall"] for m in seed_metrics])), 4)

        m1_seed_summaries[cname] = {
            "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
            "seed_runs": seed_metrics,
            "mean_macro_f1": mean_f1,
            "std_macro_f1": std_f1,
            "mean_accuracy": mean_acc,
            "mean_orig_recall": mean_orig_r,
        }
        m1_logs[cname] = best_seed_log

        ckpt_file = ckpt_dir / f"main_{cname}.pt"
        save_fusion_checkpoint(
            best_seed_model,
            ckpt_file,
            metadata={
                "phase": "A3_main",
                "candidate": cname,
                "seed": best_seed_val,
                "best_epoch": best_seed_log["best_epoch"],
                "standardized": spec["std"],
                "scaler_mean": best_seed_scaler.mean_.tolist() if best_seed_scaler is not None else None,
                "scaler_scale": best_seed_scaler.scale_.tolist() if best_seed_scaler is not None else None,
            },
        )
        record(cname, best_seed_probs, best_seed_log["train_duration_sec"], inf_sec, {
            "seed_used": best_seed_val,
            "multi_seed_mean_macro_f1": mean_f1,
            "multi_seed_std_macro_f1": std_f1,
            "checkpoint": str(ckpt_file),
        })

        if best_seed_f1 > best_m1_f1:
            best_m1_f1 = best_seed_f1
            best_m1_name = cname
            best_m1_bundle = {
                "name": cname,
                "model": best_seed_model,
                "scaler": best_seed_scaler,
                "probs": best_seed_probs,
            }

    val_probs_store["M1_best"] = best_m1_bundle["probs"]

    # Random-label negative control on full eligible train
    y_tr_shuf = rng.permutation(y_tr)
    ctrl_mdl, ctrl_sc, ctrl_log = _train_mlp_candidate(
        X_tr_joint, y_tr_shuf, X_va_joint, y_va, device=device, seed=seed, max_epochs=20, patience=5, standardize=True
    )
    X_va_ctrl = ctrl_sc.transform(X_va_joint).astype(np.float32) if ctrl_sc is not None else X_va_joint
    with torch.no_grad():
        ctrl_probs = ctrl_mdl.predict_proba(torch.tensor(X_va_ctrl, dtype=torch.float32, device=device)).cpu().numpy()
    record("Control_random_labels_M1", ctrl_probs, ctrl_log["train_duration_sec"], 0.0)

    # --- 4. Decision-Level Multimodal Fusion (M2, strictly 5-fold group-aware OOF) ---
    cv5 = StratifiedGroupKFold(n_splits=5)
    n_tr = len(y_tr)
    p_img_oof = np.full(n_tr, np.nan, dtype=np.float64)
    p_txt_oof = np.full(n_tr, np.nan, dtype=np.float64)
    p_tfidf_oof = np.full(n_tr, np.nan, dtype=np.float64)
    fold_ids = np.full(n_tr, -1, dtype=np.int64)

    t0_oof = time.perf_counter()
    for fold, (tr_idx, va_idx) in enumerate(cv5.split(X_tr_img, y_tr, oof_groups)):
        # Strict leakage assertion per fold
        assert len(set(oof_groups[tr_idx]) & set(oof_groups[va_idx])) == 0, f"OOF fold {fold} group leakage!"
        assert len(set(tr_idx) & set(va_idx)) == 0

        f_b3 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=best_c_b3, random_state=seed))])
        f_b3.fit(X_tr_img[tr_idx], y_tr[tr_idx])
        p_img_oof[va_idx] = f_b3.predict_proba(X_tr_img[va_idx])[:, 1]

        f_b2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=best_c_b2, random_state=seed))])
        f_b2.fit(X_tr_txt[tr_idx], y_tr[tr_idx])
        p_txt_oof[va_idx] = f_b2.predict_proba(X_tr_txt[va_idx])[:, 1]

        f_b1 = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, C=best_c_b1, random_state=seed)),
        ])
        f_b1.fit([tr_caps[i] for i in tr_idx], y_tr[tr_idx])
        p_tfidf_oof[va_idx] = f_b1.predict_proba([tr_caps[i] for i in va_idx])[:, 1]
        fold_ids[va_idx] = fold

    oof_sec = time.perf_counter() - t0_oof
    assert not np.isnan(p_img_oof).any() and not np.isnan(p_txt_oof).any() and not np.isnan(p_tfidf_oof).any()
    assert np.all(fold_ids >= 0)

    cos_tr = np.sum(X_tr_img * X_tr_txt, axis=1)
    cos_va = np.sum(X_va_img * X_va_txt, axis=1)

    oof_df = pd.DataFrame({
        "sample_id": tr_cache["sample_ids"],
        "oof_group_id": oof_groups,
        "fold": fold_ids,
        "y_true": y_tr,
        "p_img_oof": np.round(p_img_oof, 6),
        "p_txt_oof": np.round(p_txt_oof, 6),
        "p_tfidf_oof": np.round(p_tfidf_oof, 6),
        "clip_cosine": np.round(cos_tr, 6),
    })
    oof_df.to_csv(reports_dir / "oof_predictions_v1.csv", index=False)

    X_oof_clip = np.column_stack([p_img_oof, p_txt_oof, cos_tr])
    X_val_clip = np.column_stack([b3_val_probs, b2_val_probs, cos_va])
    t0 = time.perf_counter()
    m2_clip = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed))])
    m2_clip.fit(X_oof_clip, y_tr)
    m2c_tr_sec = time.perf_counter() - t0 + oof_sec
    t1 = time.perf_counter()
    m2c_val_probs = m2_clip.predict_proba(X_val_clip)[:, 1]
    m2c_inf_sec = time.perf_counter() - t1
    joblib.dump(m2_clip, ckpt_dir / "main_m2_decision_clip.joblib")
    record("M2_decision_clip", m2c_val_probs, m2c_tr_sec, m2c_inf_sec, {
        "features": ["p_img", "p_txt", "clip_cosine"],
        "coefficients": [round(float(x), 4) for x in m2_clip.named_steps["clf"].coef_[0]],
        "intercept": round(float(m2_clip.named_steps["clf"].intercept_[0]), 4),
    })

    X_oof_all = np.column_stack([p_img_oof, p_txt_oof, cos_tr, p_tfidf_oof])
    X_val_all = np.column_stack([b3_val_probs, b2_val_probs, cos_va, b1_val_probs])
    t0 = time.perf_counter()
    m2_all = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed))])
    m2_all.fit(X_oof_all, y_tr)
    m2a_tr_sec = time.perf_counter() - t0 + oof_sec
    t1 = time.perf_counter()
    m2a_val_probs = m2_all.predict_proba(X_val_all)[:, 1]
    m2a_inf_sec = time.perf_counter() - t1
    joblib.dump(m2_all, ckpt_dir / "main_m2_decision_clip_tfidf.joblib")
    record("M2_decision_clip_tfidf", m2a_val_probs, m2a_tr_sec, m2a_inf_sec, {
        "features": ["p_img", "p_txt", "clip_cosine", "p_tfidf"],
        "coefficients": [round(float(x), 4) for x in m2_all.named_steps["clf"].coef_[0]],
        "intercept": round(float(m2_all.named_steps["clf"].intercept_[0]), 4),
    })

    # --- 5. Learning Curves (n = 2,500 vs 5,000 vs 9,779) using identical cached embeddings & val ---
    lc_rows: list[dict[str, Any]] = []
    best_spec = mlp_specs[best_m1_name]
    for target_n in (2500, 5000, n_tr):
        if target_n == n_tr:
            sub_idx = np.arange(n_tr)
        else:
            # Group-diverse stratified subset from eligible_train
            sub_idx_list: list[int] = []
            # Balance orig (50%) and manipulated (50%)
            orig_i = np.where(y_tr == 0)[0]
            manip_i = np.where(y_tr == 1)[0]
            pick_o = rng.choice(orig_i, size=target_n // 2, replace=False)
            pick_m = rng.choice(manip_i, size=target_n - (target_n // 2), replace=False)
            sub_idx = np.sort(np.concatenate([pick_o, pick_m]))

        # B1, B2, B3
        for mname, probs in [
            ("B1_tfidf_lr", Pipeline([("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000, C=best_c_b1, random_state=seed))]).fit([tr_caps[i] for i in sub_idx], y_tr[sub_idx]).predict_proba(va_caps)[:, 1]),
            ("B2_clip_text_lr", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=best_c_b2, random_state=seed))]).fit(X_tr_txt[sub_idx], y_tr[sub_idx]).predict_proba(X_va_txt)[:, 1]),
            ("B3_clip_image_lr", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=best_c_b3, random_state=seed))]).fit(X_tr_img[sub_idx], y_tr[sub_idx]).predict_proba(X_va_img)[:, 1]),
        ]:
            met = compute_binary_metrics(y_va, probs)
            lc_rows.append({
                "train_size": int(len(sub_idx)),
                "model": mname,
                "accuracy": met["accuracy"],
                "balanced_accuracy": met["balanced_accuracy"],
                "macro_f1": met["macro_f1"],
                "roc_auc": met["roc_auc"],
                "orig_recall": met["per_class"]["0_orig"]["recall"],
                "manip_recall": met["per_class"]["1_manipulated"]["recall"],
            })

        # Best M1 architecture
        lc_mdl, lc_sc, _ = _train_mlp_candidate(
            X_tr_joint[sub_idx], y_tr[sub_idx], X_va_joint, y_va,
            device=device, seed=seed,
            hidden_dims=best_spec["hidden"], dropout=best_spec["dropout"],
            lr=best_spec["lr"], weight_decay=best_spec["wd"], standardize=best_spec["std"],
        )
        X_va_lc = lc_sc.transform(X_va_joint).astype(np.float32) if lc_sc is not None else X_va_joint
        with torch.no_grad():
            lc_p = lc_mdl.predict_proba(torch.tensor(X_va_lc, dtype=torch.float32, device=device)).cpu().numpy()
        met_m1 = compute_binary_metrics(y_va, lc_p)
        lc_rows.append({
            "train_size": int(len(sub_idx)),
            "model": best_m1_name,
            "accuracy": met_m1["accuracy"],
            "balanced_accuracy": met_m1["balanced_accuracy"],
            "macro_f1": met_m1["macro_f1"],
            "roc_auc": met_m1["roc_auc"],
            "orig_recall": met_m1["per_class"]["0_orig"]["recall"],
            "manip_recall": met_m1["per_class"]["1_manipulated"]["recall"],
        })

    # --- Save all Phase A3 outputs ---
    with open(reports_dir / "main_training_logs.json", "w", encoding="utf-8") as f:
        json.dump(m1_logs, f, indent=2)
    with open(reports_dir / "main_m1_seed_summaries.json", "w", encoding="utf-8") as f:
        json.dump(m1_seed_summaries, f, indent=2)
    with open(reports_dir / "learning_curve_report.json", "w", encoding="utf-8") as f:
        json.dump({"rows": lc_rows}, f, indent=2)

    main_metrics_payload = {
        "eligible_train_n": n_tr,
        "val_full_n": len(y_va),
        "val_donor_disjoint_n": int(val_donor_disjoint_mask.sum()),
        "selected_m1_candidate": best_m1_name,
        "models": model_results,
        "auxiliary_task_heads": aux_tasks,
    }
    with open(reports_dir / "main_metrics.json", "w", encoding="utf-8") as f:
        json.dump(main_metrics_payload, f, indent=2)

    comp_rows = []
    for name, m in model_results.items():
        ov = m["overall"]
        ovd = m["overall_donor_disjoint"]
        comp_rows.append({
            "model": name,
            "n_val": ov["n_samples"],
            "accuracy": ov["accuracy"],
            "balanced_accuracy": ov["balanced_accuracy"],
            "macro_f1": ov["macro_f1"],
            "roc_auc": ov["roc_auc"],
            "pr_auc": ov["pr_auc"],
            "orig_recall": ov["per_class"]["0_orig"]["recall"],
            "orig_fp_rate": round(1.0 - ov["per_class"]["0_orig"]["recall"], 4),
            "manip_recall": ov["per_class"]["1_manipulated"]["recall"],
            "donor_disjoint_macro_f1": ovd["macro_f1"],
            "donor_disjoint_orig_recall": ovd["per_class"]["0_orig"]["recall"],
            "train_sec": m["train_duration_sec"],
            "inf_sec": m["inference_duration_sec"],
        })
    pd.DataFrame(comp_rows).to_csv(reports_dir / "main_model_comparison.csv", index=False)

    cat_rows = []
    for name, m in model_results.items():
        for cat, cm in m["by_category"].items():
            cat_rows.append({
                "model": name,
                "manipulation_category": cat,
                "support": cm["support"],
                "accuracy_or_recall": cm["accuracy_or_recall"],
                "mean_pred_prob": cm["mean_pred_prob"],
            })
    pd.DataFrame(cat_rows).to_csv(reports_dir / "main_category_results.csv", index=False)

    # Save validation predictions internally for Phase A3 diagnostics (pristine FP + threshold + multimodal behavior)
    np.savez(
        reports_dir / "val_predictions_phase_a3.npz",
        y_val=y_va,
        **{f"prob_{k}": v for k, v in val_probs_store.items()},
    )

    _plot_main_curves(m1_logs, reports_dir / "main_training_curves.png")
    _plot_confusion_matrices(val_probs_store, y_va, reports_dir / "main_confusion_matrices.png")
    _plot_learning_curve(lc_rows, reports_dir / "learning_curve.png")

    return {
        "selected_m1": best_m1_name,
        "comparison": comp_rows,
        "learning_curves": lc_rows,
    }


if __name__ == "__main__":
    out = run_main_training(load_config())
    print("MAIN_TRAIN_DONE:", json.dumps({"selected_m1": out["selected_m1"], "comparison": out["comparison"]}))
