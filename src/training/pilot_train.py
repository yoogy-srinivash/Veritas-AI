"""Phase A2 Pilot Training: reproducible 2.5k subset, dual-preprocessing CLIP caching,
unimodal baselines, M1 feature-level fusion, crop comparison, and modality/consistency diagnostics.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest, verify_manifest_checksums
from src.data.dedup import compute_file_sha256
from src.data.embeddings import extract_and_cache_clip_embeddings
from src.data.preprocess import bbox_center_crop_retention, inspect_image_file, normalize_caption
from src.data.schema import SUPPORTED_DGM4_CATEGORIES
from src.evaluation.metrics import compute_binary_metrics, compute_category_and_subgroup_metrics
from src.models.classifiers import FeatureFusionMLP, build_fusion_features, save_fusion_checkpoint
from src.models.clip_backbone import FrozenCLIPBackbone

_DONOR_RE = re.compile(r"/(\d+)-(\d+)-(?:simswap|infoswap)\.jpg$")


def _extract_id_and_donor(df: pd.DataFrame) -> tuple[set[str], list[str | None]]:
    all_ids = set(df["original_image_id"].astype(str).tolist())
    donors: list[str | None] = []
    for p in df["image_path"].astype(str).tolist():
        m = _DONOR_RE.search(p)
        if m:
            d = m.group(2).lstrip("0") or "0"
            all_ids.add(d)
            donors.append(d)
        else:
            donors.append(None)
    return all_ids, donors


def build_pilot_manifests(
    cfg: dict[str, Any],
    pilot_train_size: int = 2500,
    cal_reserve_size: int = 500,
) -> dict[str, Any]:
    """Create deterministic, donor-safe pilot_train (2,500) and cal_reserved (500) manifests from train."""
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    meta_path = manifests_dir / "manifest_metadata_v1.json"
    checksums = verify_manifest_checksums(meta_path)
    if not all(checksums.values()):
        raise RuntimeError(f"Frozen manifest checksum failure: {checksums}")

    train_df = load_frozen_manifest(manifests_dir / "dgm4_train_dgm4_v1.csv")
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    test_df = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv")

    val_ids, _ = _extract_id_and_donor(val_df)
    test_ids, _ = _extract_id_and_donor(test_df)
    eval_all_ids = val_ids | test_ids

    _, train_donors = _extract_id_and_donor(train_df)
    train_df = train_df.copy()
    train_df["donor_id"] = train_donors

    # Exclude any train sample whose target or donor ID overlaps val/test target/donor IDs
    clean_mask = (~train_df["original_image_id"].isin(eval_all_ids)) & (
        train_df["donor_id"].isna() | ~train_df["donor_id"].isin(eval_all_ids)
    )
    clean_train = train_df[clean_mask].reset_index(drop=True)
    excluded_donor_overlap = int((~clean_mask).sum())

    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    used_groups: set[str] = set()

    def sample_balanced(pool: pd.DataFrame, total_n: int) -> pd.DataFrame:
        orig_n = total_n // 2
        manip_n = total_n - orig_n
        manip_cats = [c for c in SUPPORTED_DGM4_CATEGORIES if c != "orig"]
        base_q = manip_n // len(manip_cats)
        rem = manip_n % len(manip_cats)

        parts: list[pd.DataFrame] = []
        # Orig first
        orig_pool = pool[(pool["manipulation_category"] == "orig") & (~pool["content_group_id"].isin(used_groups))]
        idx_o = rng.choice(len(orig_pool), size=min(orig_n, len(orig_pool)), replace=False)
        picked_o = orig_pool.iloc[sorted(idx_o)]
        used_groups.update(picked_o["content_group_id"].tolist())
        parts.append(picked_o)

        for i, cat in enumerate(manip_cats):
            q = base_q + (1 if i < rem else 0)
            sub = pool[(pool["manipulation_category"] == cat) & (~pool["content_group_id"].isin(used_groups))]
            idx = rng.choice(len(sub), size=min(q, len(sub)), replace=False)
            picked = sub.iloc[sorted(idx)]
            used_groups.update(picked["content_group_id"].tolist())
            parts.append(picked)

        out = pd.concat(parts, ignore_index=True)
        perm = rng.permutation(len(out))
        return out.iloc[perm].reset_index(drop=True)

    pilot_df = sample_balanced(clean_train, pilot_train_size).drop(columns=["donor_id"])
    cal_df = sample_balanced(clean_train, cal_reserve_size).drop(columns=["donor_id"])

    # Verify strict disjointness across pilot_train, cal_reserved, val, and test
    p_groups = set(pilot_df["content_group_id"])
    c_groups = set(cal_df["content_group_id"])
    v_groups = set(val_df["content_group_id"])
    t_groups = set(test_df["content_group_id"])
    assert len(p_groups & c_groups) == 0
    assert len(p_groups & (v_groups | t_groups)) == 0
    assert len(c_groups & (v_groups | t_groups)) == 0

    pilot_csv = manifests_dir / "pilot_train_v1.csv"
    cal_csv = manifests_dir / "pilot_cal_reserved_v1.csv"
    pilot_df.to_csv(pilot_csv, index=False)
    cal_df.to_csv(cal_csv, index=False)

    pilot_meta = {
        "pilot_version": "pilot_v1",
        "parent_manifest_version": "dgm4_v1",
        "seed": int(cfg["project"]["seed"]),
        "excluded_train_for_donor_eval_overlap": excluded_donor_overlap,
        "pilot_train_count": len(pilot_df),
        "pilot_train_categories": dict(Counter(pilot_df["manipulation_category"].tolist())),
        "pilot_cal_reserved_count": len(cal_df),
        "val_count": len(val_df),
        "file_sha256": {
            pilot_csv.name: compute_file_sha256(pilot_csv),
            cal_csv.name: compute_file_sha256(cal_csv),
        },
    }
    with open(manifests_dir / "pilot_manifest_metadata_v1.json", "w", encoding="utf-8") as f:
        json.dump(pilot_meta, f, indent=2)
    return pilot_meta


def _compute_val_crop_retentions(cfg: dict[str, Any], val_df: pd.DataFrame) -> np.ndarray:
    """Compute diagnostic CLIP CenterCrop(224) bbox retention for val samples from raw test/val JSON."""
    raw_val_json = Path(cfg["resolved_paths"]["data_raw"]) / "dgm4" / "metadata" / "val.json"
    with open(raw_val_json, "r", encoding="utf-8") as f:
        raw_val = json.load(f)
    bbox_by_id = {str(it["id"]): it.get("fake_image_box") or [] for it in raw_val}

    root = get_project_root()
    with open(Path(cfg["resolved_paths"]["manifests"]) / "manifest_metadata_v1.json", "r", encoding="utf-8") as f:
        img_root = root / json.load(f)["image_root_relative"]

    rets = []
    for _, row in val_df.iterrows():
        oid = str(row["original_image_id"])
        fbox = bbox_by_id.get(oid, [])
        if len(fbox) != 4:
            rets.append(1.0)
            continue
        st = inspect_image_file(img_root / str(row["image_path"]))
        rets.append(bbox_center_crop_retention(fbox, st.width or 0, st.height or 0))
    return np.asarray(rets, dtype=np.float64)


def _train_mlp_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    seed: int = 42,
    hidden_dims: tuple[int, ...] = (256, 64),
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 40,
    patience: int = 7,
    batch_size: int = 64,
) -> tuple[FeatureFusionMLP, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = FeatureFusionMLP(input_dim=X_train.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_macro_f1 = -1.0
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
        tr_loss = tr_loss_sum / len(X_train)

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

        if val_f1 > best_macro_f1:
            best_macro_f1 = val_f1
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
    return model, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_macro_f1, 4),
        "epochs_run": len(history),
        "train_duration_sec": round(train_sec, 3),
        "history": history,
    }


def _plot_training_curves(logs: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, entry in logs.items():
        hist = entry["history"]
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_loss"] for h in hist], linestyle="--", label=f"{label} train")
        axes[0].plot(ep, [h["val_loss"] for h in hist], label=f"{label} val")
        axes[1].plot(ep, [h["val_macro_f1"] for h in hist], marker="o", markersize=3, label=label)
    axes[0].set_title("Pilot M1 Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Pilot M1 Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(model_metrics: dict[str, dict[str, Any]], out_path: Path) -> None:
    names = ["B1_tfidf_lr", "B2_clip_text_lr", "B3_clip_image_lr_clip_crop", "M1_fusion_mlp_clip_crop", "M1_fusion_mlp_pad_square"]
    avail = [n for n in names if n in model_metrics]
    fig, axes = plt.subplots(1, len(avail), figsize=(3.4 * len(avail), 3.3))
    if len(avail) == 1:
        axes = [axes]
    for ax, name in zip(axes, avail):
        cm = np.asarray(model_metrics[name]["overall"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name.replace("_", "\n"), fontsize=9)
        ax.set_xticks([0, 1], labels=["orig", "manip"])
        ax.set_yticks([0, 1], labels=["orig", "manip"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _run_contrasting_sanity_checks(
    val_df: pd.DataFrame,
    val_cache: dict[str, Any],
    best_m1: FeatureFusionMLP,
    device: torch.device,
    reports_dir: Path,
) -> dict[str, Any]:
    """Run controlled modality sensitivity and contrasting image-text sanity checks on dev data."""
    img_e = val_cache["image_embeds_norm"]
    txt_e = val_cache["text_embeds_norm"]
    y_val = val_cache["overall_labels"]
    cats = val_cache["categories"]

    def predict_m1(ie: np.ndarray, te: np.ndarray) -> np.ndarray:
        Xf = build_fusion_features(ie, te)
        with torch.no_grad():
            return best_m1.predict_proba(torch.tensor(Xf, dtype=torch.float32, device=device)).cpu().numpy()

    def eval_m1(ie: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        probs = predict_m1(ie, te)
        return probs, compute_binary_metrics(y_val, probs)

    probs_normal, met_normal = eval_m1(img_e, txt_e)
    _, met_zero_img = eval_m1(np.zeros_like(img_e), txt_e)
    _, met_zero_txt = eval_m1(img_e, np.zeros_like(txt_e))

    rng = np.random.default_rng(123)
    perm = rng.permutation(len(txt_e))
    probs_shuf_txt, met_shuf_txt = eval_m1(img_e, txt_e[perm])

    # Cosine similarity diagnostic on val across categories
    cos_sim = np.sum(img_e * txt_e, axis=1)
    cos_by_cat = {
        cat: round(float(np.mean(cos_sim[cats == cat])), 4)
        for cat in sorted(np.unique(cats).tolist())
    }

    # Build 12 manually reviewable contrasting pairs from orig val examples
    orig_idxs = np.where(cats == "orig")[0][:12]
    text_swap_idxs = np.where(cats == "text_swap")[0]
    contrasting_cases: list[dict[str, Any]] = []
    for k, idx in enumerate(orig_idxs):
        unrelated_idx = orig_idxs[(k + 6) % len(orig_idxs)]
        # Related-wrong caption: take another orig or text_swap caption
        rel_wrong_idx = text_swap_idxs[k % len(text_swap_idxs)] if len(text_swap_idxs) > 0 else unrelated_idx

        ie_single = img_e[idx : idx + 1]
        # 1. Original matched pair
        p_orig = predict_m1(ie_single, txt_e[idx : idx + 1])
        # 2. Same image + unrelated caption
        p_unrel = predict_m1(ie_single, txt_e[unrelated_idx : unrelated_idx + 1])
        # 3. Same image + text_swap caption
        p_relw = predict_m1(ie_single, txt_e[rel_wrong_idx : rel_wrong_idx + 1])
        # 4. Same caption + different image
        p_diff_img = predict_m1(img_e[unrelated_idx : unrelated_idx + 1], txt_e[idx : idx + 1])

        contrasting_cases.append(
            {
                "sample_id": str(val_df.iloc[idx]["sample_id"]),
                "image_path": str(val_df.iloc[idx]["image_path"]),
                "orig_caption": str(val_df.iloc[idx]["caption"]),
                "unrelated_caption": str(val_df.iloc[unrelated_idx]["caption"]),
                "clip_cos_orig": round(float(np.sum(ie_single * txt_e[idx : idx + 1])), 4),
                "clip_cos_unrelated": round(float(np.sum(ie_single * txt_e[unrelated_idx : unrelated_idx + 1])), 4),
                "m1_prob_orig_pair": round(float(p_orig[0]), 4),
                "m1_prob_same_img_unrelated_cap": round(float(p_unrel[0]), 4),
                "m1_prob_same_img_textswap_cap": round(float(p_relw[0]), 4),
                "m1_prob_diff_img_same_cap": round(float(p_diff_img[0]), 4),
            }
        )

    sanity_report = {
        "modality_ablation_on_val": {
            "normal_both_modalities": met_normal,
            "zeroed_image_text_only_input": met_zero_img,
            "zeroed_text_image_only_input": met_zero_txt,
            "shuffled_text_pairing_control": met_shuf_txt,
            "mean_prob_shift_on_shuffled_text": round(float(np.mean(np.abs(probs_shuf_txt - probs_normal))), 4),
        },
        "clip_cosine_similarity_by_dgm4_category": cos_by_cat,
        "contrasting_pair_summary": {
            "num_orig_anchors": len(contrasting_cases),
            "mean_m1_prob_orig_pair": round(float(np.mean([c["m1_prob_orig_pair"] for c in contrasting_cases])), 4),
            "mean_m1_prob_same_img_unrelated_cap": round(float(np.mean([c["m1_prob_same_img_unrelated_cap"] for c in contrasting_cases])), 4),
            "mean_m1_prob_same_img_textswap_cap": round(float(np.mean([c["m1_prob_same_img_textswap_cap"] for c in contrasting_cases])), 4),
            "mean_m1_prob_diff_img_same_cap": round(float(np.mean([c["m1_prob_diff_img_same_cap"] for c in contrasting_cases])), 4),
            "mean_clip_cos_orig": round(float(np.mean([c["clip_cos_orig"] for c in contrasting_cases])), 4),
            "mean_clip_cos_unrelated": round(float(np.mean([c["clip_cos_unrelated"] for c in contrasting_cases])), 4),
        },
        "contrasting_cases": contrasting_cases,
    }
    with open(reports_dir / "sanity_test_report.json", "w", encoding="utf-8") as f:
        json.dump(sanity_report, f, indent=2)

    md_lines = [
        "# Phase A2 Sanity & Consistency Diagnostic Report",
        "",
        "## 1. Modality Sensitivity on M1 Fusion (Validation Split)",
        f"- **Both Modalities**: Macro F1 = `{met_normal['macro_f1']}`, Acc = `{met_normal['accuracy']}`, ROC-AUC = `{met_normal['roc_auc']}`",
        f"- **Zeroed Image Input**: Macro F1 = `{met_zero_img['macro_f1']}`, Acc = `{met_zero_img['accuracy']}`, ROC-AUC = `{met_zero_img['roc_auc']}`",
        f"- **Zeroed Text Input**: Macro F1 = `{met_zero_txt['macro_f1']}`, Acc = `{met_zero_txt['accuracy']}`, ROC-AUC = `{met_zero_txt['roc_auc']}`",
        f"- **Shuffled Caption Control**: Macro F1 = `{met_shuf_txt['macro_f1']}`, Mean |Δprob| = `{sanity_report['modality_ablation_on_val']['mean_prob_shift_on_shuffled_text']}`",
        "",
        "## 2. CLIP Cosine Similarity Baseline Across DGM4 Categories",
    ]
    for cat, val_cos in cos_by_cat.items():
        md_lines.append(f"- `{cat}`: mean cosine = `{val_cos}`")
    md_lines += [
        "",
        "## 3. Contrasting Pair Sensitivity (12 Pristine Anchors)",
        f"- Mean M1 P(manipulated) on original pair: `{sanity_report['contrasting_pair_summary']['mean_m1_prob_orig_pair']}` (CLIP cos `{sanity_report['contrasting_pair_summary']['mean_clip_cos_orig']}`)",
        f"- Mean M1 P(manipulated) same image + unrelated caption: `{sanity_report['contrasting_pair_summary']['mean_m1_prob_same_img_unrelated_cap']}` (CLIP cos `{sanity_report['contrasting_pair_summary']['mean_clip_cos_unrelated']}`)",
        f"- Mean M1 P(manipulated) same image + text_swap caption: `{sanity_report['contrasting_pair_summary']['mean_m1_prob_same_img_textswap_cap']}`",
        f"- Mean M1 P(manipulated) different image + same caption: `{sanity_report['contrasting_pair_summary']['mean_m1_prob_diff_img_same_cap']}`",
    ]
    with open(reports_dir / "sanity_test_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    return sanity_report


def run_pilot_experiments(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute complete Phase A2 pilot extraction, training, comparison, and reporting."""
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    emb_cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build reproducible pilot manifest (2,500 train + 500 cal_reserved)
    pilot_meta = build_pilot_manifests(cfg, pilot_train_size=2500, cal_reserve_size=500)
    pilot_df = load_frozen_manifest(manifests_dir / "pilot_train_v1.csv")
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")

    with open(manifests_dir / "manifest_metadata_v1.json", "r", encoding="utf-8") as f:
        dgm4_meta = json.load(f)
    img_root = root / dgm4_meta["image_root_relative"]
    val_sha = dgm4_meta["file_sha256"]["dgm4_val_dgm4_v1.csv"]
    pilot_sha = pilot_meta["file_sha256"]["pilot_train_v1.csv"]

    # 2. Extract & cache CLIP embeddings for BOTH clip_crop and pad_square
    cache_dirs = configure_local_caches(cfg)
    backbone = FrozenCLIPBackbone(
        model_id=cfg["models"]["clip"]["backbone_id"],
        device="cuda" if torch.cuda.is_available() else "cpu",
        cache_dir=cache_dirs["hf_cache"],
        use_fp16=bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True)),
    )

    caches: dict[str, dict[str, Any]] = {}
    cache_metas: list[dict[str, Any]] = []
    for variant in ("clip_crop", "pad_square"):
        tr_data, tr_meta = extract_and_cache_clip_embeddings(
            pilot_df,
            image_root=img_root,
            backbone=backbone,
            cache_dir=emb_cache_dir,
            split_tag="pilot_train_v1",
            manifest_sha256=pilot_sha,
            preprocess_variant=variant,
            batch_size=32,
        )
        va_data, va_meta = extract_and_cache_clip_embeddings(
            val_df,
            image_root=img_root,
            backbone=backbone,
            cache_dir=emb_cache_dir,
            split_tag="dgm4_val_v1",
            manifest_sha256=val_sha,
            preprocess_variant=variant,
            batch_size=32,
        )
        caches[variant] = {"train": tr_data, "val": va_data}
        cache_metas.extend([tr_meta, va_meta])

    with open(reports_dir / "embedding_cache_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"caches": cache_metas}, f, indent=2)

    y_tr = caches["clip_crop"]["train"]["overall_labels"]
    y_val = caches["clip_crop"]["val"]["overall_labels"]
    val_cats = caches["clip_crop"]["val"]["categories"]
    val_retentions = _compute_val_crop_retentions(cfg, val_df)

    all_model_results: dict[str, dict[str, Any]] = {}
    training_logs: dict[str, Any] = {}
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)

    def record_model(name: str, val_probs: np.ndarray, train_sec: float, inf_sec: float, extra: dict[str, Any] | None = None) -> None:
        overall = compute_binary_metrics(y_val, val_probs)
        cat_sub = compute_category_and_subgroup_metrics(y_val, val_probs, val_cats, crop_retentions=val_retentions)
        all_model_results[name] = {
            "overall": overall,
            "by_category": cat_sub["by_category"],
            "subgroups": cat_sub["subgroups"],
            "train_duration_sec": round(train_sec, 4),
            "inference_duration_sec": round(inf_sec, 4),
            **(extra or {}),
        }

    # --- B0 Baselines ---
    maj_train_cls = int(Counter(y_tr.tolist()).most_common(1)[0][0])
    record_model("B0_train_majority", np.full(len(y_val), float(maj_train_cls)), 0.0, 0.0)
    record_model("B0_uniform_random", rng.uniform(0.0, 1.0, size=len(y_val)), 0.0, 0.0)
    maj_val_cls = int(Counter(y_val.tolist()).most_common(1)[0][0])
    record_model("B0_val_majority_reference", np.full(len(y_val), float(maj_val_cls)), 0.0, 0.0)

    # --- B1 TF-IDF + LogisticRegression ---
    tr_caps = [normalize_caption(c) for c in pilot_df["caption"].tolist()]
    va_caps = [normalize_caption(c) for c in val_df["caption"].tolist()]
    t0 = time.perf_counter()
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ]
    )
    tfidf_pipe.fit(tr_caps, y_tr)
    b1_tr_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    b1_probs = tfidf_pipe.predict_proba(va_caps)[:, 1]
    b1_inf_sec = time.perf_counter() - t1
    record_model("B1_tfidf_lr", b1_probs, b1_tr_sec, b1_inf_sec)

    # --- B2 CLIP Text-Only LR ---
    t0 = time.perf_counter()
    b2_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=0.1, random_state=seed))])
    b2_pipe.fit(caches["clip_crop"]["train"]["text_embeds_norm"], y_tr)
    b2_tr_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    b2_probs = b2_pipe.predict_proba(caches["clip_crop"]["val"]["text_embeds_norm"])[:, 1]
    b2_inf_sec = time.perf_counter() - t1
    record_model("B2_clip_text_lr", b2_probs, b2_tr_sec, b2_inf_sec)

    # --- B3 CLIP Image-Only LR + M1 Feature-Level Fusion MLP for BOTH preprocessing variants ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained_m1_models: dict[str, FeatureFusionMLP] = {}

    for variant in ("clip_crop", "pad_square"):
        tr_img = caches[variant]["train"]["image_embeds_norm"]
        tr_txt = caches[variant]["train"]["text_embeds_norm"]
        va_img = caches[variant]["val"]["image_embeds_norm"]
        va_txt = caches[variant]["val"]["text_embeds_norm"]

        # B3 Image-Only
        t0 = time.perf_counter()
        b3_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=0.1, random_state=seed))])
        b3_pipe.fit(tr_img, y_tr)
        b3_tr_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        b3_probs = b3_pipe.predict_proba(va_img)[:, 1]
        b3_inf_sec = time.perf_counter() - t1
        record_model(f"B3_clip_image_lr_{variant}", b3_probs, b3_tr_sec, b3_inf_sec, extra={"preprocess_variant": variant})

        # M1 Feature-Level MLP
        X_tr_f = build_fusion_features(tr_img, tr_txt)
        X_va_f = build_fusion_features(va_img, va_txt)
        m1_model, m1_log = _train_mlp_model(
            X_tr_f, y_tr, X_va_f, y_val, device=device, seed=seed, hidden_dims=(256, 64), dropout=0.25
        )
        t1 = time.perf_counter()
        with torch.no_grad():
            m1_probs = m1_model.predict_proba(torch.tensor(X_va_f, dtype=torch.float32, device=device)).cpu().numpy()
        m1_inf_sec = time.perf_counter() - t1

        ckpt_path = ckpt_dir / f"pilot_m1_{variant}.pt"
        save_fusion_checkpoint(
            m1_model,
            ckpt_path,
            metadata={"phase": "A2_pilot", "variant": variant, "best_epoch": m1_log["best_epoch"], "seed": seed},
        )
        trained_m1_models[variant] = m1_model
        training_logs[f"M1_{variant}"] = m1_log
        record_model(
            f"M1_fusion_mlp_{variant}",
            m1_probs,
            m1_log["train_duration_sec"],
            m1_inf_sec,
            extra={"preprocess_variant": variant, "best_epoch": m1_log["best_epoch"], "checkpoint": str(ckpt_path)},
        )

    # --- Random-label negative control ---
    y_tr_shuf = rng.permutation(y_tr)
    X_tr_ctrl = build_fusion_features(caches["clip_crop"]["train"]["image_embeds_norm"], caches["clip_crop"]["train"]["text_embeds_norm"])
    X_va_ctrl = build_fusion_features(caches["clip_crop"]["val"]["image_embeds_norm"], caches["clip_crop"]["val"]["text_embeds_norm"])
    ctrl_model, ctrl_log = _train_mlp_model(X_tr_ctrl, y_tr_shuf, X_va_ctrl, y_val, device=device, seed=seed, max_epochs=20, patience=5)
    with torch.no_grad():
        ctrl_probs = ctrl_model.predict_proba(torch.tensor(X_va_ctrl, dtype=torch.float32, device=device)).cpu().numpy()
    record_model("Control_random_labels_M1", ctrl_probs, ctrl_log["train_duration_sec"], 0.0)

    # --- Auxiliary task-specific diagnostic heads (actual visual & textual manipulation labels) ---
    aux_results: dict[str, Any] = {}
    y_tr_vis = caches["clip_crop"]["train"]["visual_labels"]
    y_val_vis = caches["clip_crop"]["val"]["visual_labels"]
    vis_cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_vis)
    vis_cw_dict = {0: float(vis_cw[0]), 1: float(vis_cw[1])}

    for variant in ("clip_crop", "pad_square"):
        vis_pipe = Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=0.1, class_weight=vis_cw_dict, random_state=seed))]
        )
        vis_pipe.fit(caches[variant]["train"]["image_embeds_norm"], y_tr_vis)
        vp = vis_pipe.predict_proba(caches[variant]["val"]["image_embeds_norm"])[:, 1]
        v_met = compute_binary_metrics(y_val_vis, vp)
        v_sub = compute_category_and_subgroup_metrics(y_val_vis, vp, val_cats, crop_retentions=val_retentions)
        aux_results[f"aux_visual_lr_{variant}"] = {
            "target": "visual_manipulation_label",
            "train_class_weights": {str(k): round(v, 4) for k, v in vis_cw_dict.items()},
            "overall": v_met,
            "subgroups": v_sub["subgroups"],
        }

    y_tr_txt = caches["clip_crop"]["train"]["textual_labels"]
    y_val_txt = caches["clip_crop"]["val"]["textual_labels"]
    txt_cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_txt)
    txt_cw_dict = {0: float(txt_cw[0]), 1: float(txt_cw[1])}
    txt_pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=0.1, class_weight=txt_cw_dict, random_state=seed))]
    )
    txt_pipe.fit(caches["clip_crop"]["train"]["text_embeds_norm"], y_tr_txt)
    tp = txt_pipe.predict_proba(caches["clip_crop"]["val"]["text_embeds_norm"])[:, 1]
    aux_results["aux_textual_lr"] = {
        "target": "textual_manipulation_label",
        "train_class_weights": {str(k): round(v, 4) for k, v in txt_cw_dict.items()},
        "overall": compute_binary_metrics(y_val_txt, tp),
    }

    # --- Crop-preprocessing comparison report ---
    crop_comparison = {}
    for prefix in ("B3_clip_image_lr", "M1_fusion_mlp"):
        for v in ("clip_crop", "pad_square"):
            m = all_model_results[f"{prefix}_{v}"]
            crop_comparison[f"{prefix}_{v}"] = {
                "macro_f1": m["overall"]["macro_f1"],
                "accuracy": m["overall"]["accuracy"],
                "balanced_accuracy": m["overall"]["balanced_accuracy"],
                "roc_auc": m["overall"]["roc_auc"],
                "visual_only_recall": m["subgroups"]["visual_only"]["recall"],
                "face_swap_recall": m["by_category"]["face_swap"]["accuracy_or_recall"],
                "face_attribute_recall": m["by_category"]["face_attribute"]["accuracy_or_recall"],
                "off_center_vis_recall_lt_0_5": m["subgroups"].get("vis_off_center_lt_0_5", {}).get("recall"),
                "centered_vis_recall_ge_0_5": m["subgroups"].get("vis_centered_ge_0_5", {}).get("recall"),
            }
    crop_comparison["aux_visual_head_comparison"] = {
        k: {
            "macro_f1": v["overall"]["macro_f1"],
            "visual_recall": v["overall"]["per_class"]["1_manipulated"]["recall"],
            "roc_auc": v["overall"]["roc_auc"],
            "off_center_recall": v["subgroups"].get("vis_off_center_lt_0_5", {}).get("recall"),
            "centered_recall": v["subgroups"].get("vis_centered_ge_0_5", {}).get("recall"),
        }
        for k, v in aux_results.items()
        if "visual" in k
    }
    best_variant = (
        "pad_square"
        if all_model_results["M1_fusion_mlp_pad_square"]["overall"]["macro_f1"]
        > all_model_results["M1_fusion_mlp_clip_crop"]["overall"]["macro_f1"]
        else "clip_crop"
    )
    crop_comparison["selected_variant_by_val_macro_f1"] = best_variant
    with open(reports_dir / "crop_preprocessing_comparison.json", "w", encoding="utf-8") as f:
        json.dump(crop_comparison, f, indent=2)

    # --- Save tables, JSONs, plots, and sanity tests ---
    with open(reports_dir / "pilot_training_logs.json", "w", encoding="utf-8") as f:
        json.dump(training_logs, f, indent=2)

    full_metrics = {
        "pilot_manifest": pilot_meta,
        "models": all_model_results,
        "auxiliary_task_heads": aux_results,
        "selected_variant": best_variant,
    }
    with open(reports_dir / "pilot_metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    comp_rows = []
    for name, m in all_model_results.items():
        ov = m["overall"]
        comp_rows.append(
            {
                "model": name,
                "n_val": ov["n_samples"],
                "accuracy": ov["accuracy"],
                "balanced_accuracy": ov["balanced_accuracy"],
                "macro_f1": ov["macro_f1"],
                "roc_auc": ov["roc_auc"],
                "pr_auc": ov["pr_auc"],
                "orig_recall": ov["per_class"]["0_orig"]["recall"],
                "orig_f1": ov["per_class"]["0_orig"]["f1"],
                "manip_recall": ov["per_class"]["1_manipulated"]["recall"],
                "manip_f1": ov["per_class"]["1_manipulated"]["f1"],
                "train_sec": m["train_duration_sec"],
                "inf_sec": m["inference_duration_sec"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(reports_dir / "pilot_model_comparison.csv", index=False)
    comp_df.to_csv(reports_dir / "pilot_metrics.csv", index=False)

    cat_rows = []
    for name, m in all_model_results.items():
        for cat, cm in m["by_category"].items():
            cat_rows.append(
                {
                    "model": name,
                    "manipulation_category": cat,
                    "support": cm["support"],
                    "accuracy_or_recall": cm["accuracy_or_recall"],
                    "mean_pred_prob": cm["mean_pred_prob"],
                }
            )
    pd.DataFrame(cat_rows).to_csv(reports_dir / "pilot_category_results.csv", index=False)

    _plot_training_curves(training_logs, reports_dir / "pilot_training_curves.png")
    _plot_confusion_matrices(all_model_results, reports_dir / "pilot_confusion_matrices.png")

    sanity = _run_contrasting_sanity_checks(
        val_df,
        caches[best_variant]["val"],
        trained_m1_models[best_variant],
        device=device,
        reports_dir=reports_dir,
    )

    return {
        "selected_variant": best_variant,
        "comparison": comp_rows,
        "sanity_summary": sanity["contrasting_pair_summary"],
    }


if __name__ == "__main__":
    out = run_pilot_experiments(load_config())
    print("PILOT_DONE:", json.dumps(out))
