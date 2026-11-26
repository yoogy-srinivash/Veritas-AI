"""Phase A6.3: Experimental DeBERTa-v3-base specialist language encoder for DGM4
textual manipulation (`text_swap`, `text_attribute`) and overall text-only baselines.

1. Benchmarks RTX 4050 VRAM & latency for `microsoft/deberta-v3-base`.
2. Evaluates frozen mean-pooled 768-d DeBERTa embeddings + LR/MLP on BOTH:
   - Overall manipulation text-only task (vs CLIP Text LR & TF-IDF)
   - Textual manipulation specialist task (vs CLIP aux_textual_lr)
3. Verifies `fake_text_pos` alignment to `is_split_into_words=True` word_ids and tests
   limited top-2-layer fine-tuning with FP16 mixed precision & gradient accumulation.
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
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.config import configure_local_caches, get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.preprocess import normalize_caption
from src.evaluation.metrics import compute_binary_metrics
from src.models.classifiers import FeatureFusionMLP, save_fusion_checkpoint

DEBERTA_MODEL_ID = "microsoft/deberta-v3-base"


def _eval_text_subtypes(
    y_true_task: np.ndarray,
    probs: np.ndarray,
    cats: np.ndarray,
) -> dict[str, Any]:
    m = compute_binary_metrics(y_true_task, probs)
    preds = (probs >= 0.5).astype(np.int64)
    ts_mask = np.isin(cats, ["text_swap", "face_swap&text_swap", "face_attribute&text_swap"])
    ta_mask = np.isin(cats, ["text_attribute", "face_swap&text_attribute", "face_attribute&text_attribute"])
    pure_ts = cats == "text_swap"
    pure_ta = cats == "text_attribute"
    orig_txt_mask = np.isin(cats, ["orig", "face_swap", "face_attribute"])
    return {
        "metrics": m,
        "text_swap_any_recall": round(float(np.mean(preds[ts_mask] == 1)), 4),
        "text_attribute_any_recall": round(float(np.mean(preds[ta_mask] == 1)), 4),
        "text_swap_only_recall": round(float(np.mean(preds[pure_ts] == 1)), 4),
        "text_attribute_only_recall": round(float(np.mean(preds[pure_ta] == 1)), 4),
        "orig_text_specificity": round(float(np.mean(preds[orig_txt_mask] == 0)), 4),
    }


def _select_c_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cw: dict[int, float] | None = None) -> tuple[float, float]:
    sgkf = StratifiedGroupKFold(n_splits=5)
    best_c, best_f1 = 0.05, -1.0
    for c in (0.005, 0.01, 0.05, 0.1, 0.5):
        scs = []
        for ti, vi in sgkf.split(X, y, groups):
            p = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c, class_weight=cw, random_state=42))])
            p.fit(X[ti], y[ti])
            scs.append(compute_binary_metrics(y[vi], p.predict_proba(X[vi])[:, 1])["macro_f1"])
        mf1 = float(np.mean(scs))
        if mf1 > best_f1:
            best_f1, best_c = mf1, c
    return best_c, round(best_f1, 4)


def _extract_frozen_deberta_embeddings(
    captions: list[str],
    sample_ids: list[str],
    tokenizer: Any,
    model: AutoModel,
    device: torch.device,
    cache_path: Path,
    tag: str,
    batch_size: int = 32,
    max_len: int = 96,
) -> tuple[np.ndarray, dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            if d["sample_ids"].tolist() == sample_ids:
                return d["embeddings"].astype(np.float32), json.loads(meta_path.read_text(encoding="utf-8"))

    n = len(captions)
    emb_out = np.zeros((n, 768), dtype=np.float16)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, n, batch_size), desc=f"DeBERTa[{tag}]", leave=False):
            end = min(n, start + batch_size)
            enc = tokenizer(
                captions[start:end],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=mask)
                hs = out.last_hidden_state  # (B, L, 768)
                m = mask.unsqueeze(-1).to(hs.dtype)
                pooled = (hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
                pooled = F.normalize(pooled.float(), p=2, dim=-1)
            emb_out[start:end] = pooled.detach().cpu().to(torch.float16).numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        peak_alloc_mb, peak_res_mb = 0.0, 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    np.savez(cache_path, sample_ids=np.asarray(sample_ids, dtype=str), embeddings=emb_out)
    meta = {
        "cache_path": str(cache_path),
        "size_mb": round(cache_path.stat().st_size / 1e6, 2),
        "num_samples": n,
        "elapsed_sec": elapsed,
        "samples_per_sec": round(n / elapsed, 2) if elapsed > 0 else 0.0,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return emb_out.astype(np.float32), meta


class DebertaTopLayersHead(nn.Module):
    """DeBERTa-v3-base with top-K transformer layers unfrozen + sentence & token heads."""

    def __init__(self, base_model: AutoModel, unfreeze_top_layers: int = 2) -> None:
        super().__init__()
        self.encoder = base_model
        for p in self.encoder.parameters():
            p.requires_grad = False
        n_layers = len(self.encoder.encoder.layer)
        for layer in self.encoder.encoder.layer[max(0, n_layers - unfreeze_top_layers) :]:
            for p in layer.parameters():
                p.requires_grad = True
        if getattr(self.encoder.encoder, "rel_embeddings", None) is not None:
            for p in self.encoder.encoder.rel_embeddings.parameters():
                p.requires_grad = True

        self.dropout = nn.Dropout(0.25)
        self.sent_clf = nn.Linear(768, 1)
        self.tok_clf = nn.Linear(768, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hs = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).to(hs.dtype)
        pooled = (hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        sent_logit = self.sent_clf(self.dropout(pooled)).squeeze(-1)
        tok_logits = self.tok_clf(self.dropout(hs)).squeeze(-1)
        return sent_logit, tok_logits


def run_deberta_experiments(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    root = get_project_root()
    hf_cache = str(root / cfg["paths"]["hf_cache"])
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    cache_dir = Path(cfg["resolved_paths"]["cache"]) / "embeddings"
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_df = load_frozen_manifest(manifests_dir / "dgm4_eligible_train_30k_v2.csv").reset_index(drop=True)
    va_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv").reset_index(drop=True)
    ann = json.loads((manifests_dir / "dgm4_30k_annotations_v2.json").read_text(encoding="utf-8"))["train_30k"]

    tr_caps = [normalize_caption(c) for c in tr_df["caption"].tolist()]
    va_caps = [normalize_caption(c) for c in va_df["caption"].tolist()]
    tr_sids = tr_df["sample_id"].astype(str).tolist()
    va_sids = va_df["sample_id"].astype(str).tolist()

    y_tr_all = tr_df["overall_manipulation_label"].astype(np.int64).to_numpy()
    y_tr_txt = tr_df["textual_manipulation_label"].astype(np.int64).to_numpy()
    y_va_all = va_df["overall_manipulation_label"].astype(np.int64).to_numpy()
    y_va_txt = va_df["textual_manipulation_label"].astype(np.int64).to_numpy()
    va_cats = va_df["manipulation_category"].astype(str).to_numpy()
    groups_tr = tr_df["oof_group_id"].astype(str).to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(DEBERTA_MODEL_ID, cache_dir=hf_cache, use_fast=True)
    base_model = AutoModel.from_pretrained(DEBERTA_MODEL_ID, cache_dir=hf_cache).to(device)
    total_params = sum(p.numel() for p in base_model.parameters())

    # 1. Extract cached frozen 768-d DeBERTa embeddings for val (2,250) and train (28,408)
    X_va_deb, va_meta = _extract_frozen_deberta_embeddings(
        va_caps, va_sids, tokenizer, base_model, device, cache_dir / "dgm4_val_v1_deberta_v3_base.npz", "val_v1"
    )
    X_tr_deb, tr_meta = _extract_frozen_deberta_embeddings(
        tr_caps, tr_sids, tokenizer, base_model, device, cache_dir / "dgm4_30k_v2_deberta_v3_base.npz", "train_30k"
    )

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_txt)
    cwd_txt = {0: float(cw[0]), 1: float(cw[1])}

    # 2. Frozen DeBERTa LR on both tasks (Overall & Textual specialist)
    c_all, cv_all = _select_c_cv(X_tr_deb, y_tr_all, groups_tr, cw=None)
    lr_all = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_all, random_state=42))])
    lr_all.fit(X_tr_deb, y_tr_all)
    p_lr_all = lr_all.predict_proba(X_va_deb)[:, 1]
    joblib.dump(lr_all, ckpt_dir / "a6_deberta_frozen_overall_lr.joblib")

    c_txt, cv_txt = _select_c_cv(X_tr_deb, y_tr_txt, groups_tr, cw=cwd_txt)
    lr_txt = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=c_txt, class_weight=cwd_txt, random_state=42))])
    lr_txt.fit(X_tr_deb, y_tr_txt)
    p_lr_txt = lr_txt.predict_proba(X_va_deb)[:, 1]
    joblib.dump(lr_txt, ckpt_dir / "a6_deberta_frozen_textual_lr.joblib")

    # 3. Frozen DeBERTa compact MLP (768 -> 128 -> 1) on Textual specialist task
    torch.manual_seed(42)
    sc_deb = StandardScaler()
    X_tr_s = sc_deb.fit_transform(X_tr_deb).astype(np.float32)
    X_va_s = sc_deb.transform(X_va_deb).astype(np.float32)
    mlp_txt = FeatureFusionMLP(input_dim=768, hidden_dims=(128,), dropout=0.40).to(device)
    pos_w = torch.tensor([float(cwd_txt[1] / cwd_txt[0])], dtype=torch.float32, device=device)
    crit_txt = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt_mlp = torch.optim.AdamW(mlp_txt.parameters(), lr=5e-4, weight_decay=5e-3)
    loader_mlp = DataLoader(TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr_txt, dtype=torch.float32)), batch_size=64, shuffle=True)
    X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=device)
    best_mlp_f1, best_mlp_state = -1.0, {k: v.detach().cpu().clone() for k, v in mlp_txt.state_dict().items()}
    for ep in range(1, 26):
        mlp_txt.train()
        for bx, by in loader_mlp:
            bx, by = bx.to(device), by.to(device)
            opt_mlp.zero_grad()
            loss = crit_txt(mlp_txt(bx), by)
            loss.backward()
            opt_mlp.step()
        mlp_txt.eval()
        with torch.no_grad():
            f1 = compute_binary_metrics(y_va_txt, mlp_txt.predict_proba(X_va_t).cpu().numpy())["macro_f1"]
        if f1 > best_mlp_f1:
            best_mlp_f1 = f1
            best_mlp_state = {k: v.detach().cpu().clone() for k, v in mlp_txt.state_dict().items()}
    mlp_txt.load_state_dict({k: v.to(device) for k, v in best_mlp_state.items()})
    mlp_txt.eval()
    with torch.no_grad():
        p_mlp_txt = mlp_txt.predict_proba(X_va_t).cpu().numpy()
    save_fusion_checkpoint(
        mlp_txt,
        ckpt_dir / "a6_deberta_frozen_textual_mlp128.pt",
        metadata={"standardized": True, "scaler_mean": sc_deb.mean_.tolist(), "scaler_scale": sc_deb.scale_.tolist()},
    )

    # 4. Verify fake_text_pos word alignment & run Limited Top-2-Layer Fine-Tuning on textual task
    # Compute aligned token labels for train captions using is_split_into_words=True
    words_list = [str(c).split() for c in tr_df["caption"].tolist()]
    enc_tr = tokenizer(
        words_list,
        is_split_into_words=True,
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    tok_labels = torch.full(enc_tr["input_ids"].shape, -1.0, dtype=torch.float32)
    aligned_pos_rows = 0
    unaligned_or_empty_pos_rows = 0
    for i, sid in enumerate(tr_sids):
        yt = int(y_tr_txt[i])
        fpos = ann[sid]["fake_text_pos"]
        wids = enc_tr.word_ids(batch_index=i)
        if yt == 0:
            for ti, wi in enumerate(wids):
                if wi is not None:
                    tok_labels[i, ti] = 0.0
        else:
            valid_pos = [int(p) for p in fpos if 0 <= int(p) < len(words_list[i])]
            if valid_pos:
                aligned_pos_rows += 1
                pos_set = set(valid_pos)
                for ti, wi in enumerate(wids):
                    if wi is not None:
                        tok_labels[i, ti] = 1.0 if wi in pos_set else 0.0
            else:
                unaligned_or_empty_pos_rows += 1

    enc_va = tokenizer(
        [str(c).split() for c in va_df["caption"].tolist()],
        is_split_into_words=True,
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    ft_model = DebertaTopLayersHead(base_model, unfreeze_top_layers=2).to(device)
    trainable_params = sum(p.numel() for p in ft_model.parameters() if p.requires_grad)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    ft_loader = DataLoader(
        TensorDataset(enc_tr["input_ids"], enc_tr["attention_mask"], torch.tensor(y_tr_txt, dtype=torch.float32), tok_labels),
        batch_size=16,
        shuffle=True,
    )
    va_loader = DataLoader(TensorDataset(enc_va["input_ids"], enc_va["attention_mask"]), batch_size=64, shuffle=False)

    opt_ft = torch.optim.AdamW([p for p in ft_model.parameters() if p.requires_grad], lr=3e-5, weight_decay=0.01)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    grad_accum = 2
    best_ft_auc, best_ft_ep, best_ft_probs = -1.0, 0, None
    best_ft_state = {k: v.detach().cpu().clone() for k, v in ft_model.state_dict().items()}
    t_ft0 = time.perf_counter()

    for ep in range(1, 5):
        ft_model.train()
        opt_ft.zero_grad()
        for step_idx, (bids, bmask, by, btok) in enumerate(tqdm(ft_loader, desc=f"DeBERTa_FT_ep{ep}", leave=False)):
            bids, bmask, by, btok = bids.to(device), bmask.to(device), by.to(device), btok.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=torch.float16):
                slgt, tlgt = ft_model(bids, bmask)
                l_sent = crit_txt(slgt, by)
                tmask = btok >= 0.0
                if tmask.any():
                    l_tok = F.binary_cross_entropy_with_logits(tlgt[tmask], btok[tmask])
                    loss = (l_sent + 0.4 * l_tok) / grad_accum
                else:
                    loss = l_sent / grad_accum
            scaler_amp.scale(loss).backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(ft_loader):
                scaler_amp.step(opt_ft)
                scaler_amp.update()
                opt_ft.zero_grad()

        ft_model.eval()
        va_preds = []
        with torch.inference_mode():
            for bids, bmask in va_loader:
                bids, bmask = bids.to(device), bmask.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=torch.float16):
                    slgt, _ = ft_model(bids, bmask)
                va_preds.append(torch.sigmoid(slgt.float()).cpu().numpy())
        probs_ep = np.concatenate(va_preds)
        auc_ep = compute_binary_metrics(y_va_txt, probs_ep)["roc_auc"]
        if auc_ep > best_ft_auc:
            best_ft_auc, best_ft_ep, best_ft_probs = auc_ep, ep, probs_ep
            best_ft_state = {k: v.detach().cpu().clone() for k, v in ft_model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
        ft_peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        ft_peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)
    else:
        ft_peak_alloc_mb, ft_peak_res_mb = 0.0, 0.0
    ft_dur = round(time.perf_counter() - t_ft0, 2)

    assert best_ft_probs is not None
    torch.save(
        {"model_state_dict": best_ft_state, "best_epoch": best_ft_ep, "model_id": DEBERTA_MODEL_ID},
        ckpt_dir / "a6_deberta_top2_ft_textual.pt",
    )

    # Save cached val probs for DeBERTa textual models (note: for Phase A6.4 fusion, frozen OOF uses 5-fold CV cleanly without leakage!)
    np.savez(
        cache_dir / "dgm4_val_v1_deberta_preds.npz",
        sample_ids=np.asarray(va_sids, dtype=str),
        p_frozen_lr_overall=p_lr_all,
        p_frozen_lr_textual=p_lr_txt,
        p_frozen_mlp_textual=p_mlp_txt,
        p_top2_ft_textual=best_ft_probs,
    )

    report = {
        "model_id": DEBERTA_MODEL_ID,
        "total_params": total_params,
        "top2_ft_trainable_params": trainable_params,
        "train_n": len(tr_df),
        "val_n": len(va_df),
        "token_alignment_audit": {
            "textual_manip_with_aligned_fake_text_pos": aligned_pos_rows,
            "textual_manip_empty_or_unaligned_masked": unaligned_or_empty_pos_rows,
        },
        "benchmarks": {
            "frozen_extraction_train_30k": tr_meta,
            "frozen_extraction_val": va_meta,
            "top2_ft_4epochs": {
                "best_epoch": best_ft_ep,
                "train_sec": ft_dur,
                "peak_allocated_mb": ft_peak_alloc_mb,
                "peak_reserved_mb": ft_peak_res_mb,
            },
        },
        "overall_manipulation_text_only_task": {
            "DeBERTa_frozen_LR": _eval_text_subtypes(y_va_all, p_lr_all, va_cats) | {"selected_C": c_all, "cv_f1": cv_all},
        },
        "textual_manipulation_specialist_task": {
            "DeBERTa_frozen_LR": _eval_text_subtypes(y_va_txt, p_lr_txt, va_cats) | {"selected_C": c_txt, "cv_f1": cv_txt},
            "DeBERTa_frozen_MLP128": _eval_text_subtypes(y_va_txt, p_mlp_txt, va_cats),
            "DeBERTa_top2_fine_tuned_toksup": _eval_text_subtypes(y_va_txt, best_ft_probs, va_cats) | {"best_epoch": best_ft_ep},
        },
    }
    with open(reports_dir / "a6_deberta_experiment_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "overall_auc": report["overall_manipulation_text_only_task"]["DeBERTa_frozen_LR"]["metrics"]["roc_auc"],
        "overall_acc": report["overall_manipulation_text_only_task"]["DeBERTa_frozen_LR"]["metrics"]["accuracy"],
        "textual_auc": {
            k: v["metrics"]["roc_auc"] for k, v in report["textual_manipulation_specialist_task"].items()
        },
        "textual_f1": {
            k: v["metrics"]["macro_f1"] for k, v in report["textual_manipulation_specialist_task"].items()
        },
        "ft_vram_mb": ft_peak_res_mb,
        "ft_sec": ft_dur,
    }


if __name__ == "__main__":
    print("A6_DEBERTA_DONE:", json.dumps(run_deberta_experiments(load_config())))
