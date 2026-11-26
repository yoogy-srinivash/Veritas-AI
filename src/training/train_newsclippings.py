"""Phase A5: Preprocessing validation, CLIP ViT-L/14 caching, training & evaluation
of NewsCLIPpings consistency classifiers (C0, C1, C2) and unimodal controls.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256
from src.data.embeddings import extract_and_cache_clip_embeddings
from src.data.preprocess import inspect_image_file, normalize_caption
from src.evaluation.metrics import compute_binary_metrics
from src.models.classifiers import FeatureFusionMLP, build_fusion_features, load_fusion_checkpoint, save_fusion_checkpoint
from src.models.clip_backbone import FrozenCLIPBackbone


def _select_best_c_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    c_grid: tuple[float, ...],
    seed: int = 42,
) -> tuple[float, float]:
    sgkf = StratifiedGroupKFold(n_splits=5)
    best_c = c_grid[0]
    best_score = -1.0
    for c_val in c_grid:
        fold_f1s = []
        for tr_idx, va_idx in sgkf.split(X, y, groups):
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1500, C=c_val, random_state=seed)),
                ]
            )
            pipe.fit(X[tr_idx], y[tr_idx])
            probs = pipe.predict_proba(X[va_idx])[:, 1]
            fold_f1s.append(compute_binary_metrics(y[va_idx], probs)["macro_f1"])
        mean_f1 = float(np.mean(fold_f1s))
        if mean_f1 > best_score:
            best_score = mean_f1
            best_c = c_val
    return best_c, round(best_score, 4)


def _train_mlp_candidate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    seed: int,
    hidden_dims: tuple[int, ...] = (128,),
    dropout: float = 0.40,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    max_epochs: int = 40,
    patience: int = 7,
    batch_size: int = 64,
) -> tuple[FeatureFusionMLP, StandardScaler, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train).astype(np.float32)
    X_va_s = scaler.transform(X_val).astype(np.float32)

    model = FeatureFusionMLP(input_dim=X_train.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=device)

    best_f1 = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = model.predict_proba(X_va_t).cpu().numpy()
        met = compute_binary_metrics(y_val, va_probs)
        if met["macro_f1"] > best_f1:
            best_f1 = met["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    train_sec = round(time.perf_counter() - t0, 3)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, scaler, {"best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4), "train_sec": train_sec}


def _evaluate_contextual_subgroups(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    cats = val_df["manipulation_category"].astype(str).to_numpy()
    sims = val_df["similarity_score"].astype(float).to_numpy()
    preds = (y_prob >= threshold).astype(np.int64)

    by_method: dict[str, dict[str, Any]] = {}
    for c in sorted(np.unique(cats).tolist()):
        m = cats == c
        target = 0 if c == "consistent_match" else 1
        by_method[c] = {
            "support": int(m.sum()),
            "target_label": target,
            "accuracy_or_recall": round(float(np.mean(preds[m] == target)), 4),
            "mean_pred_prob": round(float(np.mean(y_prob[m])), 4),
        }

    # Obvious vs hard mismatch quartiles using retrieval similarity_score among mismatched pairs
    mis_mask = y_true == 1
    mis_sims = sims[mis_mask]
    q_med = float(np.median(mis_sims))
    hard_mask = mis_mask & (sims >= q_med)
    easier_mask = mis_mask & (sims < q_med)

    # Same-caption & same-image contrasting pairs
    cap_groups: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    img_groups: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(val_df.itertuples(index=False)):
        lbl = int(y_true[i])
        cap_groups[str(row.original_caption_id)][lbl].append(float(y_prob[i]))
        img_groups[str(row.original_image_id)][lbl].append(float(y_prob[i]))

    cap_pair_acc = []
    cap_rank_acc = []
    for lbl_map in cap_groups.values():
        if 0 in lbl_map and 1 in lbl_map:
            p0, p1 = lbl_map[0][0], lbl_map[1][0]
            cap_pair_acc.append(float((p0 < threshold) and (p1 >= threshold)))
            cap_rank_acc.append(float(p1 > p0))

    img_pair_acc = []
    img_rank_acc = []
    for lbl_map in img_groups.values():
        if 0 in lbl_map and 1 in lbl_map:
            p0, p1 = lbl_map[0][0], lbl_map[1][0]
            img_pair_acc.append(float((p0 < threshold) and (p1 >= threshold)))
            img_rank_acc.append(float(p1 > p0))

    return {
        "by_category": by_method,
        "mismatch_similarity_median": round(q_med, 4),
        "hard_semantic_mismatches_recall": round(float(np.mean(preds[hard_mask] == 1)), 4),
        "hard_semantic_mismatches_support": int(hard_mask.sum()),
        "lower_similarity_mismatches_recall": round(float(np.mean(preds[easier_mask] == 1)), 4),
        "lower_similarity_mismatches_support": int(easier_mask.sum()),
        "same_caption_contrasting": {
            "count": len(cap_pair_acc),
            "both_correct_rate": round(float(np.mean(cap_pair_acc)), 4) if cap_pair_acc else None,
            "pairwise_ranking_acc": round(float(np.mean(cap_rank_acc)), 4) if cap_rank_acc else None,
        },
        "same_image_contrasting": {
            "count": len(img_pair_acc),
            "both_correct_rate": round(float(np.mean(img_pair_acc)), 4) if img_pair_acc else None,
            "pairwise_ranking_acc": round(float(np.mean(img_rank_acc)), 4) if img_rank_acc else None,
        },
    }


def run_newsclippings_training_and_eval(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    nc_img_root = Path(cfg["resolved_paths"]["data_processed"]) / "newsclippings_subset"
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_path = manifests_dir / "newsclippings_train_v1.csv"
    val_path = manifests_dir / "newsclippings_val_v1.csv"
    cal_path = manifests_dir / "newsclippings_cal_v1.csv"
    test_path = manifests_dir / "newsclippings_test_v1.csv"

    train_df = load_frozen_manifest(train_path)
    val_df = load_frozen_manifest(val_path)
    cal_df = load_frozen_manifest(cal_path)
    test_df = load_frozen_manifest(test_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = FrozenCLIPBackbone(
        model_id=cfg["models"]["clip"]["backbone_id"],
        device=device,
        cache_dir=root / cfg["paths"]["hf_cache"],
        use_fp16=bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True)),
        local_files_only=True,
    )

    # 1. Validate preprocessing across all NewsCLIPpings partitions (token lengths + image decodability)
    # Note: zero test model predictions are computed or inspected here; only raw caption length & image integrity.
    prep_audit: dict[str, Any] = {}
    for pname, pdf in [("train", train_df), ("val", val_df), ("cal", cal_df), ("test", test_df)]:
        caps = [normalize_caption(c) for c in pdf["caption"].tolist()]
        tok_lens = backbone.count_tokens(caps)
        n_trunc = sum(1 for tl in tok_lens if tl > backbone.MAX_TEXT_TOKENS)
        empty_caps = sum(1 for c in caps if not c)
        bad_imgs = 0
        for rel in pdf["image_path"].astype(str).tolist():
            if not inspect_image_file(nc_img_root / rel).decodable:
                bad_imgs += 1
        prep_audit[pname] = {
            "count": len(pdf),
            "bad_images": bad_imgs,
            "empty_captions": empty_caps,
            "token_len_median": int(np.median(tok_lens)),
            "token_len_max": int(max(tok_lens)),
            "truncated_over_77_count": n_trunc,
            "truncated_over_77_pct": round(100.0 * n_trunc / len(pdf), 2),
        }

    # 2. Extract and cache frozen CLIP ViT-L/14 (clip_crop, L2-normalized, batch size 32) ONLY for train and val
    tr_cache, tr_meta = extract_and_cache_clip_embeddings(
        train_df,
        image_root=nc_img_root,
        backbone=backbone,
        cache_dir=cache_dir,
        split_tag="nc_train",
        manifest_sha256=compute_file_sha256(train_path),
        preprocess_variant="clip_crop",
        batch_size=32,
    )
    va_cache, va_meta = extract_and_cache_clip_embeddings(
        val_df,
        image_root=nc_img_root,
        backbone=backbone,
        cache_dir=cache_dir,
        split_tag="nc_val",
        manifest_sha256=compute_file_sha256(val_path),
        preprocess_variant="clip_crop",
        batch_size=32,
    )

    X_tr_img = tr_cache["image_embeds_norm"]
    X_tr_txt = tr_cache["text_embeds_norm"]
    y_tr = tr_cache["consistency_labels"].astype(np.int64)
    groups_tr = train_df["content_group_id"].astype(str).to_numpy()

    X_va_img = va_cache["image_embeds_norm"]
    X_va_txt = va_cache["text_embeds_norm"]
    y_va = va_cache["consistency_labels"].astype(np.int64)

    X_tr_joint = build_fusion_features(X_tr_img, X_tr_txt)
    X_va_joint = build_fusion_features(X_va_img, X_va_txt)
    cos_tr = X_tr_joint[:, -1]
    cos_va = X_va_joint[:, -1]

    results: dict[str, Any] = {}
    val_probs_map: dict[str, np.ndarray] = {}
    comp_rows: list[dict[str, Any]] = []

    def _record(name: str, probs: np.ndarray, thr: float = 0.5, extra: dict[str, Any] | None = None) -> None:
        m = compute_binary_metrics(y_va, probs, threshold=thr)
        sub = _evaluate_contextual_subgroups(val_df, y_va, probs, threshold=thr)
        entry = {"threshold": thr, **m, "subgroups": sub, **(extra or {})}
        results[name] = entry
        val_probs_map[name] = probs
        comp_rows.append(
            {
                "model": name,
                "threshold": thr,
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "matched_recall": m["per_class"]["0_orig"]["recall"],
                "mismatch_recall": m["per_class"]["1_manipulated"]["recall"],
                "hard_mismatch_recall": sub["hard_semantic_mismatches_recall"],
                "same_cap_pair_acc": sub["same_caption_contrasting"]["both_correct_rate"],
                "same_cap_rank_acc": sub["same_caption_contrasting"]["pairwise_ranking_acc"],
            }
        )

    # Diagnostic Unimodal Baselines (image-only & text-only on consistency target)
    c_img, cv_img = _select_best_c_group_cv(X_tr_img, y_tr, groups_tr, (0.005, 0.01, 0.05, 0.1, 0.5))
    uni_img = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_img, random_state=42))])
    uni_img.fit(X_tr_img, y_tr)
    p_uni_img = uni_img.predict_proba(X_va_img)[:, 1]
    joblib.dump(uni_img, ckpt_dir / "nc_uni_image_lr.joblib")
    _record("Uni_image_only_lr", p_uni_img, extra={"selected_C": c_img, "group_cv_macro_f1": cv_img})

    c_txt, cv_txt = _select_best_c_group_cv(X_tr_txt, y_tr, groups_tr, (0.005, 0.01, 0.05, 0.1, 0.5))
    uni_txt = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_txt, random_state=42))])
    uni_txt.fit(X_tr_txt, y_tr)
    p_uni_txt = uni_txt.predict_proba(X_va_txt)[:, 1]
    joblib.dump(uni_txt, ckpt_dir / "nc_uni_text_lr.joblib")
    _record("Uni_text_only_lr", p_uni_txt, extra={"selected_C": c_txt, "group_cv_macro_f1": cv_txt})

    # C0: CLIP Cosine Similarity thresholded exclusively on train development data
    # Higher score (1 - cos) / 2 in [0, 1] indicates mismatch (lower cosine similarity)
    c0_score_tr = np.clip((1.0 - cos_tr) / 2.0, 0.0, 1.0)
    c0_score_va = np.clip((1.0 - cos_va) / 2.0, 0.0, 1.0)
    grid_th = np.linspace(0.30, 0.48, 73)
    best_th = 0.39
    best_tr_f1 = -1.0
    for th in grid_th:
        f1_tr = compute_binary_metrics(y_tr, c0_score_tr, threshold=float(th))["macro_f1"]
        if f1_tr > best_tr_f1:
            best_tr_f1 = f1_tr
            best_th = float(th)
    equiv_cos_th = round(1.0 - 2.0 * best_th, 4)
    # Also fit 1D logistic regression on [-cos_tr] cleanly for probability mapping check
    c0_lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    c0_lr.fit((-cos_tr).reshape(-1, 1), y_tr)
    joblib.dump(c0_lr, ckpt_dir / "nc_c0_cosine_lr.joblib")
    _record(
        "C0_clip_cosine_dev_thresh",
        c0_score_va,
        thr=round(best_th, 4),
        extra={"train_selected_cos_threshold": equiv_cos_th, "train_macro_f1": round(best_tr_f1, 4)},
    )

    # C1: Regularized Logistic Regression on 3,073-d joint CLIP features
    c_c1, cv_c1 = _select_best_c_group_cv(X_tr_joint, y_tr, groups_tr, (0.001, 0.005, 0.01, 0.05, 0.1, 0.5))
    c1_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=c_c1, random_state=42))])
    c1_pipe.fit(X_tr_joint, y_tr)
    p_c1 = c1_pipe.predict_proba(X_va_joint)[:, 1]
    joblib.dump(c1_pipe, ckpt_dir / "nc_c1_linear_3073.joblib")
    _record("C1_linear_3073", p_c1, extra={"selected_C": c_c1, "group_cv_macro_f1": cv_c1})

    # C2: Compact Regularized MLP candidates (single 128-unit hidden layer & 128-32 two-layer)
    c2_specs = {
        "C2_mlp_128_scaled": {"hidden": (128,), "dropout": 0.40, "lr": 5e-4, "wd": 1e-2, "seeds": (42, 123, 777)},
        "C2_mlp_128_32_scaled": {"hidden": (128, 32), "dropout": 0.40, "lr": 5e-4, "wd": 1e-2, "seeds": (42, 123, 777)},
    }
    for cname, spec in c2_specs.items():
        seed_runs = []
        best_s_f1 = -1.0
        best_bundle = None
        for s in spec["seeds"]:
            mdl, sc, log = _train_mlp_candidate(
                X_tr_joint, y_tr, X_va_joint, y_va,
                device=device, seed=s,
                hidden_dims=spec["hidden"], dropout=spec["dropout"],
                lr=spec["lr"], weight_decay=spec["wd"],
            )
            X_va_s = sc.transform(X_va_joint).astype(np.float32)
            with torch.no_grad():
                probs = mdl.predict_proba(torch.tensor(X_va_s, dtype=torch.float32, device=device)).cpu().numpy()
            met = compute_binary_metrics(y_va, probs)
            seed_runs.append({"seed": s, **met, **log})
            if met["macro_f1"] > best_s_f1:
                best_s_f1 = met["macro_f1"]
                best_bundle = (mdl, sc, probs, log, s)

        assert best_bundle is not None
        mdl, sc, best_probs, best_log, best_seed = best_bundle
        ckpt_path = ckpt_dir / f"nc_{cname}.pt"
        save_fusion_checkpoint(
            mdl,
            ckpt_path,
            metadata={
                "phase": "A5_newsclippings",
                "task": "image_text_consistency",
                "candidate": cname,
                "seed": best_seed,
                "best_epoch": best_log["best_epoch"],
                "standardized": True,
                "scaler_mean": sc.mean_.tolist(),
                "scaler_scale": sc.scale_.tolist(),
            },
        )
        _record(
            cname,
            best_probs,
            extra={
                "seed_used": best_seed,
                "multi_seed_mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in seed_runs])), 4),
                "multi_seed_std_macro_f1": round(float(np.std([r["macro_f1"] for r in seed_runs])), 4),
                "checkpoint": str(ckpt_path),
            },
        )

    # Diagnostic comparison: run frozen DGM4 M1_reg_128_32_scaled on NewsCLIPpings val
    # (Different task: DGM4 predicts dataset manipulation, NOT NewsCLIPpings mismatch)
    dgm4_mdl, dgm4_payload = load_fusion_checkpoint(ckpt_dir / "main_M1_reg_128_32_scaled.pt", device=device)
    dgm4_meta = dgm4_payload["metadata"]
    dgm4_mean = np.asarray(dgm4_meta["scaler_mean"], dtype=np.float32)
    dgm4_scale = np.asarray(dgm4_meta["scaler_scale"], dtype=np.float32)
    X_va_dgm4 = ((X_va_joint - dgm4_mean) / np.where(dgm4_scale == 0.0, 1.0, dgm4_scale)).astype(np.float32)
    with torch.no_grad():
        p_dgm4_diag = dgm4_mdl.predict_proba(torch.tensor(X_va_dgm4, dtype=torch.float32, device=device)).cpu().numpy()
    _record(
        "Diagnostic_DGM4_M1_reg_cross_task",
        p_dgm4_diag,
        extra={"task_note": "Cross-task diagnostic only: trained on DGM4 manipulation, NOT NewsCLIPpings consistency."},
    )

    # Select strongest consistency candidate by validation macro_f1 (breaking ties via ROC-AUC)
    candidates = ("C0_clip_cosine_dev_thresh", "C1_linear_3073", "C2_mlp_128_scaled", "C2_mlp_128_32_scaled")
    best_cand = max(candidates, key=lambda k: (results[k]["macro_f1"], results[k]["roc_auc"]))

    # Save reports and plots
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(reports_dir / "newsclippings_model_comparison.csv", index=False, encoding="utf-8")

    # Plot ROC/PR curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    plot_models = [
        ("C0 (CLIP cosine)", "C0_clip_cosine_dev_thresh"),
        ("C1 (Linear 3073)", "C1_linear_3073"),
        ("C2 (MLP 128)", "C2_mlp_128_scaled"),
        ("C2 (MLP 128-32)", "C2_mlp_128_32_scaled"),
        ("Uni Image", "Uni_image_only_lr"),
        ("Uni Text", "Uni_text_only_lr"),
    ]
    for label_str, key in plot_models:
        pr = val_probs_map[key]
        fpr, tpr, _ = roc_curve(y_va, pr)
        prec, rec, _ = precision_recall_curve(y_va, pr)
        axes[0].plot(fpr, tpr, label=f"{label_str} ({roc_auc_score(y_va, pr):.3f})")
        axes[1].plot(rec, prec, label=f"{label_str} ({average_precision_score(y_va, pr):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("NewsCLIPpings Validation ROC")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7)
    axes[1].set_title("NewsCLIPpings Validation PR")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(reports_dir / "nc_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Plot category breakdown for C0 vs best model
    cats_list = sorted(results[best_cand]["subgroups"]["by_category"].keys())
    x_pos = np.arange(len(cats_list))
    c0_vals = [results["C0_clip_cosine_dev_thresh"]["subgroups"]["by_category"][c]["accuracy_or_recall"] for c in cats_list]
    best_vals = [results[best_cand]["subgroups"]["by_category"][c]["accuracy_or_recall"] for c in cats_list]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x_pos - 0.18, c0_vals, width=0.35, label="C0 (CLIP cosine)")
    ax.bar(x_pos + 0.18, best_vals, width=0.35, label=f"Best ({best_cand})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats_list, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("NewsCLIPpings Val Accuracy/Recall by Pair Type")
    ax.legend()
    plt.tight_layout()
    fig.savefig(reports_dir / "nc_negative_type_breakdown.png", dpi=150)
    plt.close(fig)

    summary_payload = {
        "selected_consistency_candidate": best_cand,
        "preprocessing_validation": prep_audit,
        "clip_extraction_cache_meta": {"train": tr_meta, "val": va_meta},
        "test_partition_reserved_untouched": True,
        "models": results,
    }
    with open(reports_dir / "newsclippings_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return {
        "selected_consistency_candidate": best_cand,
        "selected_val_metrics": {k: results[best_cand][k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc")},
        "c0_val_metrics": {k: results["C0_clip_cosine_dev_thresh"][k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc")},
        "c1_val_metrics": {k: results["C1_linear_3073"][k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc")},
        "uni_img_auc": results["Uni_image_only_lr"]["roc_auc"],
        "uni_txt_auc": results["Uni_text_only_lr"]["roc_auc"],
        "dgm4_diag_auc": results["Diagnostic_DGM4_M1_reg_cross_task"]["roc_auc"],
    }


if __name__ == "__main__":
    print("NEWSCLIPPINGS_TRAIN_DONE:", json.dumps(run_newsclippings_training_and_eval(load_config())))
