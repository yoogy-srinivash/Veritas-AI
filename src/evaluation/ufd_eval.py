"""Phase A4: Pretrained UniversalFakeDetect evaluation, UnbiasedGenImage-aligned controls,
robustness suite, and qualitative failure analysis on GenImage.
"""

from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from tqdm import tqdm

from src.config import configure_local_caches, get_project_root, load_config
from src.data.preprocess import build_ufd_image_transform, load_rgb_image
from src.evaluation.metrics import compute_binary_metrics
from src.models.clip_backbone import FrozenCLIPBackbone
from src.models.ufd_detector import UniversalFakeDetectHead


def _bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric_fn: Callable[[np.ndarray, np.ndarray], float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(metric_fn(yt, y_prob[idx])))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _extract_ufd_features(
    image_paths: list[Path],
    backbone: FrozenCLIPBackbone,
    ufd_transform: Any,
    batch_size: int = 32,
    pil_post_fn: Callable[[Image.Image], Image.Image] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract raw UNNORMALIZED 768-d CLIP features using official UFD CenterCrop(224) preprocessing."""
    n = len(image_paths)
    feats = np.zeros((n, 768), dtype=np.float32)

    if backbone.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for start in tqdm(range(0, n, batch_size), desc="UFD_extract", leave=False):
        end = min(n, start + batch_size)
        imgs = []
        for p in image_paths[start:end]:
            im = load_rgb_image(p)
            if pil_post_fn is not None:
                im = pil_post_fn(im)
            imgs.append(ufd_transform(im))
        batch_t = torch.stack(imgs)
        raw_feat, _ = backbone.encode_image_tensors(batch_t)
        feats[start:end] = raw_feat.cpu().numpy()

    if backbone.device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0
    elapsed = time.perf_counter() - t0
    assert np.isfinite(feats).all()

    return feats, {
        "num_images": n,
        "elapsed_sec": round(elapsed, 3),
        "images_per_sec": round(n / elapsed, 2) if elapsed > 0 else 0.0,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }


def _jpeg_recompress(img: Image.Image, qf: int) -> Image.Image:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=qf)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def _resize_shortest(img: Image.Image, target_short: int = 256) -> Image.Image:
    w, h = img.size
    scale = target_short / min(w, h)
    return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)


def _resize_square_224(img: Image.Image) -> Image.Image:
    return img.resize((224, 224), Image.Resampling.BICUBIC)


def _off_center_crop_224(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w < 224 or h < 224:
        return img
    # Deterministic top-left corner crop (tests spatial shift sensitivity vs CenterCrop)
    return img.crop((0, 0, 224, 224))


def evaluate_universal_fake_detect(cfg: dict[str, Any], batch_size: int = 32) -> dict[str, Any]:
    """Run complete Phase A4 UniversalFakeDetect evaluation, bias controls, robustness, and error analysis."""
    cache_dirs = configure_local_caches(cfg)
    root = get_project_root()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    emb_cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    emb_cache_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(manifests_dir / "genimage_manifest_metadata_v1.json", "r", encoding="utf-8") as f:
        gi_meta = json.load(f)
    gi_df = pd.read_csv(manifests_dir / "genimage_eval_v1.csv")
    bias_df = pd.read_csv(reports_dir / "genimage_metadata_table.csv")
    img_root = root / gi_meta["image_root_relative"]

    # Load frozen CLIP ViT-L/14 + official UniversalFakeDetect linear head
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = FrozenCLIPBackbone(
        model_id=cfg["models"]["clip"]["backbone_id"],
        device=device,
        cache_dir=cache_dirs["hf_cache"],
        use_fp16=bool(cfg["models"]["clip"].get("use_fp16_on_cuda", True)),
    )
    ufd_head = UniversalFakeDetectHead.from_pretrained(
        root / cfg["models"]["ufd"]["local_weights_path"],
        device="cpu",
    )
    ufd_transform = build_ufd_image_transform()

    y_true = gi_df["image_origin_label"].astype(np.int64).to_numpy()
    gens = bias_df["generator_folder"].astype(str).to_numpy()
    abs_paths = [img_root / str(p) for p in gi_df["image_path"].astype(str)]

    # 1. Extract & cache raw UNNORMALIZED UFD features on original raw images
    ufd_cache_npz = emb_cache_dir / f"genimage_eval_v1_ufd_raw_{gi_meta['manifest_sha256'][:12]}.npz"
    if ufd_cache_npz.exists():
        with np.load(ufd_cache_npz, allow_pickle=False) as d:
            assert d["sample_ids"].tolist() == gi_df["sample_id"].astype(str).tolist()
            raw_feats = d["image_embeds_raw_ufd"]
        raw_timing = {"loaded_from_cache": True}
    else:
        raw_feats, raw_timing = _extract_ufd_features(abs_paths, backbone, ufd_transform, batch_size=batch_size)
        np.savez(
            ufd_cache_npz,
            sample_ids=np.asarray(gi_df["sample_id"].astype(str).tolist(), dtype=str),
            image_embeds_raw_ufd=raw_feats,
            image_origin_labels=y_true,
            generators=np.asarray(gens.tolist(), dtype=str),
        )

    def score_features(feats: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return ufd_head.predict_proba(torch.tensor(feats, dtype=torch.float32)).numpy()

    probs_raw = score_features(raw_feats)
    overall_raw = compute_binary_metrics(y_true, probs_raw, threshold=0.5)
    overall_raw["roc_auc_ci95"] = _bootstrap_ci(y_true, probs_raw, lambda yt, yp: roc_auc_score(yt, yp))
    overall_raw["pr_auc_ci95"] = _bootstrap_ci(y_true, probs_raw, lambda yt, yp: average_precision_score(yt, yp))
    overall_raw["real_fp_rate"] = round(1.0 - overall_raw["per_class"]["0_orig"]["recall"], 4)
    overall_raw["synthetic_fn_rate"] = round(1.0 - overall_raw["per_class"]["1_manipulated"]["recall"], 4)

    # Disjoint dev-threshold diagnostic (50% dev split to check optimal threshold -> evaluated on held-out 50%)
    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(len(y_true))
    dev_half, eval_half = perm_idx[: len(y_true) // 2], perm_idx[len(y_true) // 2 :]
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.1, 0.9, 17):
        f1 = compute_binary_metrics(y_true[dev_half], probs_raw[dev_half], threshold=float(th))["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(round(th, 2))
    disjoint_th_eval = compute_binary_metrics(y_true[eval_half], probs_raw[eval_half], threshold=best_th)
    official_th_on_eval_half = compute_binary_metrics(y_true[eval_half], probs_raw[eval_half], threshold=0.5)

    # Generator-specific metrics (raw)
    gen_rows = []
    for gen in sorted(np.unique(gens).tolist()):
        m = gens == gen
        gm = compute_binary_metrics(y_true[m], probs_raw[m], threshold=0.5)
        gen_rows.append(
            {
                "generator": gen,
                "support": int(m.sum()),
                "real_support": gm["per_class"]["0_orig"]["support"],
                "fake_support": gm["per_class"]["1_manipulated"]["support"],
                "accuracy": gm["accuracy"],
                "balanced_accuracy": gm["balanced_accuracy"],
                "macro_f1": gm["macro_f1"],
                "roc_auc": gm["roc_auc"],
                "pr_auc": gm["pr_auc"],
                "real_recall": gm["per_class"]["0_orig"]["recall"],
                "real_fp_rate": round(1.0 - gm["per_class"]["0_orig"]["recall"], 4),
                "fake_recall": gm["per_class"]["1_manipulated"]["recall"],
                "fake_fn_rate": round(1.0 - gm["per_class"]["1_manipulated"]["recall"], 4),
            }
        )
    pd.DataFrame(gen_rows).to_csv(reports_dir / "ufd_generator_metrics.csv", index=False)

    # 2. Controlled Bias-Aligned Conditions & Robustness Suite
    robustness_specs: list[tuple[str, Callable[[Image.Image], Image.Image] | None, str]] = [
        ("jpeg_qf96_unbiased_aligned", lambda im: _jpeg_recompress(im, 96), "Both real and fake aligned to JPEG QF=96 (UnbiasedGenImage QF alignment control)"),
        ("jpeg_qf90", lambda im: _jpeg_recompress(im, 90), "JPEG recompression QF=90"),
        ("jpeg_qf70", lambda im: _jpeg_recompress(im, 70), "JPEG recompression QF=70"),
        ("jpeg_qf50", lambda im: _jpeg_recompress(im, 50), "JPEG recompression QF=50"),
        ("resize_shortest_256", lambda im: _resize_shortest(im, 256), "Bicubic resize shortest edge=256 before CenterCrop(224)"),
        ("resize_224_square", _resize_square_224, "Bicubic resize directly to 224x224 before CenterCrop(224)"),
        ("gaussian_blur_sigma1", lambda im: im.filter(ImageFilter.GaussianBlur(radius=1.0)), "Gaussian blur sigma=1.0"),
        ("gaussian_blur_sigma2", lambda im: im.filter(ImageFilter.GaussianBlur(radius=2.0)), "Gaussian blur sigma=2.0"),
        ("off_center_crop_224", _off_center_crop_224, "Top-left 224x224 crop instead of CenterCrop(224)"),
    ]

    robustness_results: dict[str, Any] = {
        "raw_original": {
            "description": "Original unperturbed GenImage images with official UFD CenterCrop(224)",
            **overall_raw,
            "timing": raw_timing,
        }
    }
    rob_table_rows = [
        {
            "condition": "raw_original",
            "n": overall_raw["n_samples"],
            "accuracy": overall_raw["accuracy"],
            "balanced_accuracy": overall_raw["balanced_accuracy"],
            "macro_f1": overall_raw["macro_f1"],
            "roc_auc": overall_raw["roc_auc"],
            "pr_auc": overall_raw["pr_auc"],
            "real_recall": overall_raw["per_class"]["0_orig"]["recall"],
            "fake_recall": overall_raw["per_class"]["1_manipulated"]["recall"],
            "delta_acc_vs_raw": 0.0,
            "delta_auc_vs_raw": 0.0,
        }
    ]

    probs_qf96 = None
    for cond_name, fn, desc in robustness_specs:
        feats_c, timing_c = _extract_ufd_features(abs_paths, backbone, ufd_transform, batch_size=batch_size, pil_post_fn=fn)
        probs_c = score_features(feats_c)
        if cond_name == "jpeg_qf96_unbiased_aligned":
            probs_qf96 = probs_c
        met_c = compute_binary_metrics(y_true, probs_c, threshold=0.5)
        met_c["real_fp_rate"] = round(1.0 - met_c["per_class"]["0_orig"]["recall"], 4)
        met_c["synthetic_fn_rate"] = round(1.0 - met_c["per_class"]["1_manipulated"]["recall"], 4)
        robustness_results[cond_name] = {"description": desc, **met_c, "timing": timing_c}
        rob_table_rows.append(
            {
                "condition": cond_name,
                "n": met_c["n_samples"],
                "accuracy": met_c["accuracy"],
                "balanced_accuracy": met_c["balanced_accuracy"],
                "macro_f1": met_c["macro_f1"],
                "roc_auc": met_c["roc_auc"],
                "pr_auc": met_c["pr_auc"],
                "real_recall": met_c["per_class"]["0_orig"]["recall"],
                "fake_recall": met_c["per_class"]["1_manipulated"]["recall"],
                "delta_acc_vs_raw": round(met_c["accuracy"] - overall_raw["accuracy"], 4),
                "delta_auc_vs_raw": round((met_c["roc_auc"] or 0.0) - (overall_raw["roc_auc"] or 0.0), 4),
            }
        )

    # Also evaluate controlled size-matched >=224px subset under QF=96 (256..600px slice)
    size_matched_mask = (
        (bias_df["width"] >= 256)
        & (bias_df["height"] >= 256)
        & (bias_df["width"] <= 600)
        & (bias_df["height"] <= 600)
    ).to_numpy()
    size_matched_eval = {}
    if probs_qf96 is not None and len(np.unique(y_true[size_matched_mask])) > 1:
        sm_raw = compute_binary_metrics(y_true[size_matched_mask], probs_raw[size_matched_mask], threshold=0.5)
        sm_qf96 = compute_binary_metrics(y_true[size_matched_mask], probs_qf96[size_matched_mask], threshold=0.5)
        size_matched_eval = {
            "support": int(size_matched_mask.sum()),
            "real_support": int((y_true[size_matched_mask] == 0).sum()),
            "fake_support": int((y_true[size_matched_mask] == 1).sum()),
            "raw_metrics": sm_raw,
            "qf96_aligned_metrics": sm_qf96,
            "limitation_note": (
                "Aligning JPEG QF=96 and filtering to 256-600px mitigates format/compression and extreme size shortcuts, "
                "but does not fully reproduce UnbiasedGenImage because exact ImageNet semantic class matching and original QF=96 filtering require the 500GB full corpus."
            ),
        }

    # Sub-224px slice check
    sub224_mask = bias_df["is_sub_224"].to_numpy()
    sub224_eval = {
        "support": int(sub224_mask.sum()),
        "real_count": int((y_true[sub224_mask] == 0).sum()) if sub224_mask.any() else 0,
        "fake_count": int((y_true[sub224_mask] == 1).sum()) if sub224_mask.any() else 0,
        "mean_prob": round(float(np.mean(probs_raw[sub224_mask])), 4) if sub224_mask.any() else None,
        "accuracy_at_0_5": round(float(np.mean((probs_raw[sub224_mask] >= 0.5) == y_true[sub224_mask])), 4) if sub224_mask.any() else None,
    }

    pd.DataFrame(rob_table_rows).to_csv(reports_dir / "ufd_robustness_report.csv", index=False)

    # 3. Failure Case Analysis (FPs on real, FNs on fake, low-res failures)
    fp_mask = (y_true == 0) & (probs_raw >= 0.5)
    fn_mask = (y_true == 1) & (probs_raw < 0.5)

    def _collect_examples(mask: np.ndarray, sort_desc: bool, k: int = 10) -> list[dict[str, Any]]:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        order = np.argsort(-probs_raw[idxs]) if sort_desc else np.argsort(probs_raw[idxs])
        chosen = idxs[order[:k]]
        out = []
        for i in chosen:
            row = bias_df.iloc[i]
            out.append(
                {
                    "sample_id": str(row["sample_id"]),
                    "generator_folder": str(row["generator_folder"]),
                    "true_label": int(y_true[i]),
                    "ufd_prob_synthetic": round(float(probs_raw[i]), 4),
                    "ufd_prob_qf96": round(float(probs_qf96[i]), 4) if probs_qf96 is not None else None,
                    "image_path": str(row["image_path"]),
                    "format": str(row["image_format"]),
                    "dimensions": f"{int(row['width'])}x{int(row['height'])}",
                    "file_size_kb": round(float(row["file_size_bytes"]) / 1024.0, 1),
                    "jpeg_qf_est": None if pd.isna(row["jpeg_qf_est"]) else int(row["jpeg_qf_est"]),
                }
            )
        return out

    failure_report = {
        "total_real": int((y_true == 0).sum()),
        "real_fp_count": int(fp_mask.sum()),
        "total_fake": int((y_true == 1).sum()),
        "fake_fn_count": int(fn_mask.sum()),
        "sub_224_analysis": sub224_eval,
        "top_10_real_false_positives": _collect_examples(fp_mask, sort_desc=True, k=10),
        "top_10_synthetic_false_negatives": _collect_examples(fn_mask, sort_desc=False, k=10),
        "fn_by_generator": {
            gen: int(((gens == gen) & fn_mask).sum()) for gen in sorted(np.unique(gens).tolist())
        },
        "fp_by_generator_folder": {
            gen: int(((gens == gen) & fp_mask).sum()) for gen in sorted(np.unique(gens).tolist())
        },
    }
    with open(reports_dir / "ufd_failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(failure_report, f, indent=2)

    # 4. Plots: Confusion matrices, ROC/PR curves, Robustness chart
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, (title, p_arr) in zip(axes, [("Raw GenImage (t=0.5)", probs_raw), ("JPEG QF=96 Aligned (t=0.5)", probs_qf96)]):
        cm = np.asarray(compute_binary_metrics(y_true, p_arr, threshold=0.5)["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1], labels=["Real (0)", "Synthetic (1)"])
        ax.set_yticks([0, 1], labels=["Real (0)", "Synthetic (1)"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11)
    plt.tight_layout()
    fig.savefig(reports_dir / "ufd_confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for lbl_name, p_arr in [("Raw GenImage", probs_raw), ("JPEG QF=96 Aligned", probs_qf96)]:
        fpr, tpr, _ = roc_curve(y_true, p_arr)
        prec, rec, _ = precision_recall_curve(y_true, p_arr)
        axes[0].plot(fpr, tpr, label=f"{lbl_name} (AUC={roc_auc_score(y_true, p_arr):.3f})")
        axes[1].plot(rec, prec, label=f"{lbl_name} (AP={average_precision_score(y_true, p_arr):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("UniversalFakeDetect ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)
    axes[1].set_title("UniversalFakeDetect Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(reports_dir / "ufd_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    rob_df = pd.DataFrame(rob_table_rows)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(rob_df))
    ax.bar(x - 0.18, rob_df["accuracy"], width=0.35, label="Accuracy @0.5")
    ax.bar(x + 0.18, rob_df["roc_auc"], width=0.35, label="ROC-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(rob_df["condition"], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("UniversalFakeDetect Robustness Across Perturbations")
    ax.legend()
    plt.tight_layout()
    fig.savefig(reports_dir / "ufd_robustness_chart.png", dpi=150)
    plt.close(fig)

    summary = {
        "ufd_weights": str(cfg["models"]["ufd"]["local_weights_path"]),
        "clip_backbone": cfg["models"]["clip"]["backbone_id"],
        "official_threshold_0_5_raw": overall_raw,
        "disjoint_threshold_analysis": {
            "dev_half_selected_threshold": best_th,
            "eval_half_official_0_5": official_th_on_eval_half,
            "eval_half_dev_threshold": disjoint_th_eval,
        },
        "size_matched_256_600_control": size_matched_eval,
        "sub_224_analysis": sub224_eval,
        "per_generator": gen_rows,
        "robustness": robustness_results,
        "modern_generator_limitation": (
            "GenImage covers 8 generators from 2021-2023 (ADM, BigGAN, GLIDE, VQDM, SD v1.4, SD v1.5, Midjourney v5-era, Wukong); "
            "it does not include newer 2024-2026 generators (e.g., Flux, SD3, Midjourney v6+, Sora/Imagen3), so generalization to unreleased generators is not claimed."
        ),
    }
    with open(reports_dir / "ufd_evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "raw_overall": overall_raw,
        "qf96_overall": robustness_results["jpeg_qf96_unbiased_aligned"],
        "robustness_table": rob_table_rows,
        "per_generator": gen_rows,
        "failure_counts": {"real_fp": int(fp_mask.sum()), "fake_fn": int(fn_mask.sum())},
    }


if __name__ == "__main__":
    print("UFD_EVAL_DONE:", json.dumps(evaluate_universal_fake_detect(load_config())))
