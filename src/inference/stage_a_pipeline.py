"""Unified Multimodal Verification Inference Pipeline (Stage A + Phase A6 Presets).

Exposes independent, task-separated specialist assessments:
- ``synthetic_image_prob_raw``: UniversalFakeDetect (Stage A) or bias-controlled CLIP synthetic MLP (Phase A6).
- ``manipulation_prob_raw``: DGM4 multimodal fusion candidate (Stage A 3,073-d or Phase A6 3,841-d CLIP+DeBERTa).
- ``visual_manipulation_prob_raw``: DGM4 auxiliary visual head on L2-normalized CLIP image features (image-only).
- ``textual_manipulation_prob_raw``: DGM4 textual head (Stage A CLIP text LR or Phase A6 DeBERTa-v3-base).
- ``image_text_mismatch_prob_raw``: NewsCLIPpings consistency classifier using both modalities.
- ``clip_cosine_similarity``: Cosine similarity between normalized CLIP image and caption embeddings.
- ``model_status``: Explicit availability and inference status per specialist head.

Design invariants:
- Preserves Stage A default behavior via ``preset="stage_a"``.
- Supports Phase A6 optimized candidates via ``preset="phase_a6"``.
- No fabricated scores when inputs or checkpoints are missing/invalid.
- No hardcoded FAKE overrides or combined confidence averages.
- ``verdict``, ``calibrated_confidence``, and ``explanation`` stay ``None`` until Stage B.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from src.config import configure_local_caches, get_project_root, load_config
from src.data.preprocess import (
    build_multimodal_image_transform,
    build_ufd_image_transform,
    load_rgb_image,
    normalize_caption,
)
from src.inference.contracts import StageAInferenceOutput
from src.models.classifiers import build_fusion_features, load_fusion_checkpoint
from src.models.clip_backbone import FrozenCLIPBackbone
from src.models.ufd_detector import UniversalFakeDetectHead
from src.training.train_a6_deberta import DEBERTA_MODEL_ID, DebertaTopLayersHead


class StageAVerificationPipeline:
    """Unified verification inference wrapper with strict specialist & modality separation."""

    DEFAULT_DGM4_CANDIDATE = "M1_reg_128_32_scaled"
    DEFAULT_CONSISTENCY_CANDIDATE = "C0_cosine_lr"

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        preset: str = "stage_a",
        candidate_name: str | None = None,
        consistency_candidate: str = DEFAULT_CONSISTENCY_CANDIDATE,
        synthetic_candidate: str | None = None,
        textual_candidate: str | None = None,
        device: str | torch.device | None = None,
        backbone: FrozenCLIPBackbone | None = None,
        local_files_only: bool = True,
        checkpoint_overrides: dict[str, str | Path | None] | None = None,
    ) -> None:
        if preset not in {"stage_a", "phase_a6", "phase_a7"}:
            raise ValueError(
                f"Unsupported preset {preset!r}; expected 'stage_a', 'phase_a6', or 'phase_a7'."
            )

        self.cfg = cfg or load_config()
        configure_local_caches(self.cfg)
        self.root = get_project_root()
        self.preset = preset
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        overrides = checkpoint_overrides or {}

        if preset == "stage_a":
            self.candidate_name = candidate_name or self.DEFAULT_DGM4_CANDIDATE
            self.synthetic_candidate = synthetic_candidate or "Frozen_UniversalFakeDetect"
            self.textual_candidate = textual_candidate or "StageA_CLIP_aux_textual_lr"
            aux_vis_default = "main_aux_visual_lr.joblib"
        elif preset == "phase_a6":
            self.candidate_name = candidate_name or "A6_M1_mlp_256_64_clip_deberta"
            self.synthetic_candidate = synthetic_candidate or "A6_Syn_MLP_128_NormCLIP"
            self.textual_candidate = textual_candidate or "A6_DeBERTa_top2_ft_textual"
            aux_vis_default = "a6_v2_aux_visual_lr.joblib"
        else:
            self.candidate_name = candidate_name or "HAMMER_pretrained"
            self.synthetic_candidate = synthetic_candidate or "A6_Syn_MLP_128_NormCLIP"
            self.textual_candidate = None
            aux_vis_default = ""

        self.consistency_candidate = consistency_candidate
        clip_cfg = self.cfg["models"]["clip"]
        ufd_cfg = self.cfg["models"]["ufd"]
        ckpt_dir = self.root / self.cfg["paths"]["checkpoints"]
        hf_cache = str(self.root / self.cfg["paths"]["hf_cache"])

        self.load_status: dict[str, str] = {}
        try:
            self.backbone = backbone or FrozenCLIPBackbone(
                model_id=clip_cfg["backbone_id"],
                device=self.device,
                cache_dir=hf_cache,
                use_fp16=bool(clip_cfg.get("use_fp16_on_cuda", True)),
                local_files_only=local_files_only,
            )
            self.load_status["clip_backbone"] = "loaded"
        except Exception as exc:
            self.backbone = None
            self.load_status["clip_backbone"] = f"unavailable:{type(exc).__name__}"

        self.mm_transform = build_multimodal_image_transform(variant="clip_crop")
        self.ufd_transform = build_ufd_image_transform()

        # 1. Synthetic-image detector
        self.ufd_head = None
        self.syn_a6_model = None
        self.syn_a6_mean: np.ndarray | None = None
        self.syn_a6_scale: np.ndarray | None = None
        if self.synthetic_candidate == "Frozen_UniversalFakeDetect":
            ufd_path = overrides.get("ufd", self.root / ufd_cfg["local_weights_path"])
            self._try_load_ufd(Path(ufd_path) if ufd_path is not None else None)
        elif self.synthetic_candidate == "A6_Syn_MLP_128_NormCLIP":
            syn_path = overrides.get("ufd", ckpt_dir / "a6_syn_mlp_128_norm_clip.pt")
            self._try_load_a6_synthetic(Path(syn_path) if syn_path is not None else None)
        else:
            self.load_status["synthetic_image"] = f"unsupported_candidate:{self.synthetic_candidate}"

        self.hammer = None
        self.aux_visual_head = None
        self.aux_textual_head = None
        self.deberta_tokenizer = None
        self.deberta_frozen_model = None
        self.deberta_ft_head = None
        self.deberta_mlp_model = None
        self.deberta_mlp_mean: np.ndarray | None = None
        self.deberta_mlp_scale: np.ndarray | None = None
        self.m1_model = None
        self.m1_scaler_mean: np.ndarray | None = None
        self.m1_scaler_scale: np.ndarray | None = None
        self.m2_model = None
        self.b3_image_head = None
        self.b2_text_head = None
        self.consistency_c0_lr = None
        self.consistency_c1_lr = None
        self.consistency_c2_model = None
        self.consistency_c2_mean: np.ndarray | None = None
        self.consistency_c2_scale: np.ndarray | None = None

        if self.preset == "phase_a7":
            from src.models.hammer_adapter import HAMMERAdapter

            hammer_ckpt = overrides.get("hammer", ckpt_dir / "HAMMER_checkpoint_best.pth")
            if hammer_ckpt is None or not Path(hammer_ckpt).exists():
                self.load_status["hammer"] = "missing_checkpoint"
                self.load_status["overall_manipulation"] = "missing_checkpoint"
            else:
                try:
                    self.hammer = HAMMERAdapter(
                        checkpoint_path=Path(hammer_ckpt),
                        cfg=self.cfg,
                        device=self.device,
                        local_files_only=local_files_only,
                    )
                    self.load_status["hammer"] = "loaded"
                    self.load_status["overall_manipulation"] = "loaded"
                except Exception as exc:
                    self.hammer = None
                    self.load_status["hammer"] = f"unavailable:{type(exc).__name__}"
                    self.load_status["overall_manipulation"] = f"unavailable:{type(exc).__name__}"

            self._load_consistency_head(ckpt_dir, consistency_candidate, overrides)
            return

        # 2. Auxiliary visual head (always L2-normalized CLIP image features)
        self.aux_visual_head = self._try_load_joblib(
            overrides.get("aux_visual", ckpt_dir / aux_vis_default),
            "visual_manipulation",
        )

        # 3. Auxiliary textual head (CLIP LR for stage_a; DeBERTa frozen or top2-FT for phase_a6)

        needs_frozen_deberta = (
            "deberta" in self.candidate_name.lower()
            or self.textual_candidate in {"A6_DeBERTa_frozen_textual_mlp128", "A6_DeBERTa_frozen_textual_lr"}
        )
        if needs_frozen_deberta or self.textual_candidate == "A6_DeBERTa_top2_ft_textual":
            try:
                self.deberta_tokenizer = AutoTokenizer.from_pretrained(
                    DEBERTA_MODEL_ID, cache_dir=hf_cache, use_fast=True, local_files_only=local_files_only
                )
                if needs_frozen_deberta:
                    self.deberta_frozen_model = AutoModel.from_pretrained(
                        DEBERTA_MODEL_ID, cache_dir=hf_cache, local_files_only=local_files_only
                    ).to(self.device)
                    self.deberta_frozen_model.eval()
                    for p in self.deberta_frozen_model.parameters():
                        p.requires_grad = False
                self.load_status["deberta_backbone"] = "loaded"
            except Exception as exc:
                self.deberta_tokenizer = None
                self.deberta_frozen_model = None
                self.load_status["deberta_backbone"] = f"unavailable:{type(exc).__name__}"

        if self.textual_candidate == "StageA_CLIP_aux_textual_lr":
            self.aux_textual_head = self._try_load_joblib(
                overrides.get("aux_textual", ckpt_dir / "main_aux_textual_lr.joblib"),
                "textual_manipulation",
            )
        elif self.textual_candidate == "A6_v2_aux_textual_lr":
            self.aux_textual_head = self._try_load_joblib(
                overrides.get("aux_textual", ckpt_dir / "a6_v2_aux_textual_lr.joblib"),
                "textual_manipulation",
            )
        elif self.textual_candidate == "A6_DeBERTa_top2_ft_textual":
            p_ft = overrides.get("aux_textual", ckpt_dir / "a6_deberta_top2_ft_textual.pt")
            self._try_load_deberta_ft(Path(p_ft) if p_ft is not None else None, hf_cache, local_files_only)
        elif self.textual_candidate == "A6_DeBERTa_frozen_textual_mlp128":
            p_mlp = overrides.get("aux_textual", ckpt_dir / "a6_deberta_frozen_textual_mlp128.pt")
            self._try_load_deberta_mlp(Path(p_mlp) if p_mlp is not None else None)
        else:
            self.load_status["textual_manipulation"] = f"unsupported_candidate:{self.textual_candidate}"

        # 4. DGM4 overall manipulation head
        self.m1_model = None
        self.m1_scaler_mean: np.ndarray | None = None
        self.m1_scaler_scale: np.ndarray | None = None
        self.m2_model = None
        self.b3_image_head = None
        self.b2_text_head = None
        self._load_dgm4_head(ckpt_dir, self.candidate_name, overrides)

        # 5. NewsCLIPpings consistency head
        self.consistency_c0_lr = None
        self.consistency_c1_lr = None
        self.consistency_c2_model = None
        self.consistency_c2_mean: np.ndarray | None = None
        self.consistency_c2_scale: np.ndarray | None = None
        self._load_consistency_head(ckpt_dir, consistency_candidate, overrides)

    def _try_load_ufd(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self.load_status["synthetic_image"] = "missing_checkpoint"
            return
        try:
            self.ufd_head = UniversalFakeDetectHead.from_pretrained(path, device=self.device)
            self.load_status["synthetic_image"] = "loaded"
        except Exception as exc:
            self.ufd_head = None
            self.load_status["synthetic_image"] = f"error:{type(exc).__name__}"

    def _try_load_a6_synthetic(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self.load_status["synthetic_image"] = "missing_checkpoint"
            return
        try:
            self.syn_a6_model, payload = load_fusion_checkpoint(path, device=self.device)
            meta = payload.get("metadata", {})
            if meta.get("standardized") and meta.get("scaler_mean") is not None:
                self.syn_a6_mean = np.asarray(meta["scaler_mean"], dtype=np.float32)
                self.syn_a6_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
            self.load_status["synthetic_image"] = "loaded"
        except Exception as exc:
            self.syn_a6_model = None
            self.load_status["synthetic_image"] = f"error:{type(exc).__name__}"

    def _try_load_deberta_ft(self, path: Path | None, hf_cache: str, local_files_only: bool) -> None:
        if path is None or not path.exists():
            self.load_status["textual_manipulation"] = "missing_checkpoint"
            return
        try:
            base = AutoModel.from_pretrained(DEBERTA_MODEL_ID, cache_dir=hf_cache, local_files_only=local_files_only)
            ft = DebertaTopLayersHead(base, unfreeze_top_layers=2)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            ft.load_state_dict(payload["model_state_dict"])
            ft.to(self.device).eval()
            for p in ft.parameters():
                p.requires_grad = False
            self.deberta_ft_head = ft
            self.load_status["textual_manipulation"] = "loaded"
        except Exception as exc:
            self.deberta_ft_head = None
            self.load_status["textual_manipulation"] = f"error:{type(exc).__name__}"

    def _try_load_deberta_mlp(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self.load_status["textual_manipulation"] = "missing_checkpoint"
            return
        try:
            self.deberta_mlp_model, payload = load_fusion_checkpoint(path, device=self.device)
            meta = payload.get("metadata", {})
            if meta.get("standardized") and meta.get("scaler_mean") is not None:
                self.deberta_mlp_mean = np.asarray(meta["scaler_mean"], dtype=np.float32)
                self.deberta_mlp_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
            self.load_status["textual_manipulation"] = "loaded"
        except Exception as exc:
            self.deberta_mlp_model = None
            self.load_status["textual_manipulation"] = f"error:{type(exc).__name__}"

    def _try_load_joblib(self, path_like: str | Path | None, status_key: str) -> Any | None:
        if path_like is None:
            self.load_status[status_key] = "missing_checkpoint"
            return None
        p = Path(path_like)
        if not p.exists():
            self.load_status[status_key] = "missing_checkpoint"
            return None
        try:
            obj = joblib.load(p)
            self.load_status[status_key] = "loaded"
            return obj
        except Exception as exc:
            self.load_status[status_key] = f"error:{type(exc).__name__}"
            return None

    def _load_dgm4_head(
        self,
        ckpt_dir: Path,
        candidate_name: str,
        overrides: dict[str, str | Path | None],
    ) -> None:
        m1_paths = {
            "M1_ref_256_64_unscaled": ckpt_dir / "main_M1_ref_256_64_unscaled.pt",
            "M1_reg_128_32_scaled": ckpt_dir / "main_M1_reg_128_32_scaled.pt",
            "M1_single_128_scaled": ckpt_dir / "main_M1_single_128_scaled.pt",
            "A6_v2_M1_single_128_scaled": ckpt_dir / "a6_v2_M1_single_128_scaled.pt",
            "A6_M1_mlp_128_clip_deberta": ckpt_dir / "a6_A6_M1_mlp_128_clip_deberta.pt",
            "A6_M1_mlp_256_64_clip_deberta": ckpt_dir / "a6_A6_M1_mlp_256_64_clip_deberta.pt",
        }
        if candidate_name in m1_paths:
            p = overrides.get("dgm4_manipulation", m1_paths[candidate_name])
            if p is None or not Path(p).exists():
                self.load_status["overall_manipulation"] = "missing_checkpoint"
                return
            try:
                self.m1_model, payload = load_fusion_checkpoint(p, device=self.device)
                meta = payload.get("metadata", {})
                if meta.get("standardized") and meta.get("scaler_mean") is not None and meta.get("scaler_scale") is not None:
                    self.m1_scaler_mean = np.asarray(meta["scaler_mean"], dtype=np.float32)
                    self.m1_scaler_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
                self.load_status["overall_manipulation"] = "loaded"
            except Exception as exc:
                self.m1_model = None
                self.load_status["overall_manipulation"] = f"error:{type(exc).__name__}"
        elif candidate_name == "M2_decision_clip":
            p_m2 = overrides.get("dgm4_manipulation", ckpt_dir / "main_m2_decision_clip.joblib")
            p_b3 = ckpt_dir / "main_b3_clip_image_lr.joblib"
            p_b2 = ckpt_dir / "main_b2_clip_text_lr.joblib"
            if p_m2 is None or not (Path(p_m2).exists() and p_b3.exists() and p_b2.exists()):
                self.load_status["overall_manipulation"] = "missing_checkpoint"
                return
            try:
                self.m2_model = joblib.load(p_m2)
                self.b3_image_head = joblib.load(p_b3)
                self.b2_text_head = joblib.load(p_b2)
                self.load_status["overall_manipulation"] = "loaded"
            except Exception as exc:
                self.m2_model = None
                self.load_status["overall_manipulation"] = f"error:{type(exc).__name__}"
        else:
            self.load_status["overall_manipulation"] = f"unsupported_candidate:{candidate_name}"

    def _load_consistency_head(
        self,
        ckpt_dir: Path,
        consistency_candidate: str,
        overrides: dict[str, str | Path | None],
    ) -> None:
        if consistency_candidate == "C0_cosine_lr":
            p = overrides.get("consistency", ckpt_dir / "nc_c0_cosine_lr.joblib")
            self.consistency_c0_lr = self._try_load_joblib(p, "image_text_consistency")
        elif consistency_candidate == "C1_linear_3073":
            p = overrides.get("consistency", ckpt_dir / "nc_c1_linear_3073.joblib")
            self.consistency_c1_lr = self._try_load_joblib(p, "image_text_consistency")
        elif consistency_candidate in {"C2_mlp_128_scaled", "C2_mlp_128_32_scaled"}:
            p = overrides.get("consistency", ckpt_dir / f"nc_{consistency_candidate}.pt")
            if p is None or not Path(p).exists():
                self.load_status["image_text_consistency"] = "missing_checkpoint"
                return
            try:
                self.consistency_c2_model, payload = load_fusion_checkpoint(p, device=self.device)
                meta = payload.get("metadata", {})
                if meta.get("standardized") and meta.get("scaler_mean") is not None and meta.get("scaler_scale") is not None:
                    self.consistency_c2_mean = np.asarray(meta["scaler_mean"], dtype=np.float32)
                    self.consistency_c2_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
                self.load_status["image_text_consistency"] = "loaded"
            except Exception as exc:
                self.consistency_c2_model = None
                self.load_status["image_text_consistency"] = f"error:{type(exc).__name__}"
        else:
            self.load_status["image_text_consistency"] = f"unsupported_candidate:{consistency_candidate}"

    @staticmethod
    def _try_coerce_pil(image: str | Path | Image.Image | None) -> tuple[Image.Image | None, str]:
        if image is None:
            return None, "missing_image"
        try:
            if isinstance(image, Image.Image):
                im = image.convert("RGB")
            else:
                im = load_rgb_image(image)
            if im.size[0] <= 0 or im.size[1] <= 0:
                return None, "invalid_image_dimensions"
            return im, "ok"
        except Exception as exc:
            return None, f"invalid_image:{type(exc).__name__}"

    @torch.inference_mode()
    def _encode_deberta_frozen(self, clean_cap: str) -> np.ndarray | None:
        if self.deberta_tokenizer is None or self.deberta_frozen_model is None:
            return None
        enc = self.deberta_tokenizer([clean_cap], padding=True, truncation=True, max_length=96, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda"), dtype=torch.float16):
            hs = self.deberta_frozen_model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(hs.dtype)
            pooled = (hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            pooled = F.normalize(pooled.float(), p=2, dim=-1)
        return pooled.detach().cpu().numpy().astype(np.float32)

    def _predict_dgm4_manipulation_single(
        self,
        img_norm_np: np.ndarray,
        txt_norm_np: np.ndarray,
        deb_norm_np: np.ndarray | None,
        cos_sim: float,
    ) -> tuple[float | None, str]:
        if self.m1_model is not None:
            joint = build_fusion_features(img_norm_np, txt_norm_np)
            if self.m1_model.input_dim == 3841:
                if deb_norm_np is None:
                    return None, self.load_status.get("deberta_backbone", "unavailable:deberta_missing")
                joint = np.concatenate([joint, deb_norm_np], axis=1).astype(np.float32)
            if self.m1_scaler_mean is not None and self.m1_scaler_scale is not None:
                scale = np.where(self.m1_scaler_scale == 0.0, 1.0, self.m1_scaler_scale)
                joint = ((joint - self.m1_scaler_mean) / scale).astype(np.float32)
            with torch.no_grad():
                t = torch.tensor(joint, dtype=torch.float32, device=self.device)
                return round(float(self.m1_model.predict_proba(t).item()), 6), "ok"
        if self.m2_model is not None and self.b3_image_head is not None and self.b2_text_head is not None:
            p_img = float(self.b3_image_head.predict_proba(img_norm_np)[:, 1][0])
            p_txt = float(self.b2_text_head.predict_proba(txt_norm_np)[:, 1][0])
            dec = np.array([[p_img, p_txt, cos_sim]], dtype=np.float64)
            return round(float(self.m2_model.predict_proba(dec)[:, 1][0]), 6), "ok"
        return None, self.load_status.get("overall_manipulation", "unavailable")

    def _predict_consistency_mismatch_single(
        self,
        img_norm_np: np.ndarray,
        txt_norm_np: np.ndarray,
        cos_sim: float,
    ) -> tuple[float | None, str]:
        if self.consistency_c0_lr is not None:
            prob = float(self.consistency_c0_lr.predict_proba(np.array([[-cos_sim]], dtype=np.float64))[:, 1][0])
            return round(prob, 6), "ok"
        if self.consistency_c1_lr is not None:
            joint = build_fusion_features(img_norm_np, txt_norm_np)
            prob = float(self.consistency_c1_lr.predict_proba(joint)[:, 1][0])
            return round(prob, 6), "ok"
        if self.consistency_c2_model is not None:
            joint = build_fusion_features(img_norm_np, txt_norm_np)
            if self.consistency_c2_mean is not None and self.consistency_c2_scale is not None:
                scale = np.where(self.consistency_c2_scale == 0.0, 1.0, self.consistency_c2_scale)
                joint = ((joint - self.consistency_c2_mean) / scale).astype(np.float32)
            with torch.no_grad():
                t = torch.tensor(joint, dtype=torch.float32, device=self.device)
                return round(float(self.consistency_c2_model.predict_proba(t).item()), 6), "ok"
        return None, self.load_status.get("image_text_consistency", "unavailable")

    def _predict_phase_a7(
        self,
        pil_img: Image.Image | None,
        img_err: str | None,
        clean_cap: str,
        sample_id: str | None,
    ) -> StageAInferenceOutput:
        """Run simplified Phase A7 inference (HAMMER + A6_Syn + CLIP cosine)."""
        has_valid_img = pil_img is not None
        has_valid_txt = bool(clean_cap)
        status: dict[str, str] = {
            "clip_backbone": self.load_status["clip_backbone"],
            "hammer": self.load_status.get("hammer", "unavailable"),
        }

        syn_prob: float | None = None
        vis_prob: float | None = None
        txt_prob: float | None = None
        manip_prob: float | None = None
        mismatch_prob: float | None = None
        cos_sim: float | None = None
        type_probs: dict[str, float] | None = None
        bbox_xyxy: list[float] | None = None
        bbox_norm: list[float] | None = None
        manip_tokens: list[dict[str, Any]] | None = None

        # 1. Image-only synthetic detector (shared CLIP ViT-L/14 + A6_Syn_MLP_128_NormCLIP)
        if not has_valid_img:
            status["synthetic_image"] = f"skipped:{img_err}"
        elif self.backbone is None:
            status["synthetic_image"] = "unavailable:clip_backbone_missing"
        elif self.syn_a6_model is None:
            status["synthetic_image"] = self.load_status.get("synthetic_image", "unavailable")
        else:
            assert pil_img is not None
            ufd_t = self.ufd_transform(pil_img).unsqueeze(0)
            _, ufd_norm = self.backbone.encode_image_tensors(ufd_t)
            x_syn = ufd_norm.detach().cpu().numpy().astype(np.float32)
            if self.syn_a6_mean is not None and self.syn_a6_scale is not None:
                s_arr = np.where(self.syn_a6_scale == 0.0, 1.0, self.syn_a6_scale)
                x_syn = ((x_syn - self.syn_a6_mean) / s_arr).astype(np.float32)
            syn_prob = round(
                float(
                    self.syn_a6_model.predict_proba(
                        torch.tensor(x_syn, dtype=torch.float32, device=self.device)
                    ).item()
                ),
                6,
            )
            status["synthetic_image"] = "ok"

        # 2. Contextual consistency (shared CLIP ViT-L/14 cosine similarity + C0_cosine_lr)
        if not (has_valid_img and has_valid_txt):
            reason = img_err if not has_valid_img else "missing_or_empty_caption"
            status["clip_cosine"] = f"skipped:{reason}"
            status["image_text_consistency"] = f"skipped:{reason}"
        elif self.backbone is None:
            status["clip_cosine"] = "unavailable:clip_backbone_missing"
            status["image_text_consistency"] = "unavailable:clip_backbone_missing"
        else:
            assert pil_img is not None
            mm_t = self.mm_transform(pil_img).unsqueeze(0)
            _, img_norm_t = self.backbone.encode_image_tensors(mm_t)
            _, txt_norm_t = self.backbone.encode_texts([clean_cap])
            img_norm_np = img_norm_t.detach().cpu().numpy().astype(np.float32)
            txt_norm_np = txt_norm_t.detach().cpu().numpy().astype(np.float32)
            cos_sim = round(float(np.sum(img_norm_np * txt_norm_np)), 6)
            status["clip_cosine"] = "ok"
            mismatch_prob, status["image_text_consistency"] = (
                self._predict_consistency_mismatch_single(img_norm_np, txt_norm_np, cos_sim)
            )

        # 3. Multimodal manipulation & grounding (pretrained HAMMER)
        if not (has_valid_img and has_valid_txt):
            reason = img_err if not has_valid_img else "missing_or_empty_caption"
            status["overall_manipulation"] = f"skipped:{reason}"
            status["visual_manipulation"] = f"skipped:{reason}"
            status["textual_manipulation"] = f"skipped:{reason}"
        elif self.hammer is None:
            err = self.load_status.get("hammer", "unavailable")
            status["overall_manipulation"] = err
            status["visual_manipulation"] = err
            status["textual_manipulation"] = err
        else:
            assert pil_img is not None
            h_pred = self.hammer.predict(pil_img, clean_cap)
            manip_prob = round(h_pred.manipulation_prob_raw, 6)
            vis_prob = round(max(h_pred.face_swap_prob_raw, h_pred.face_attribute_prob_raw), 6)
            txt_prob = round(max(h_pred.text_swap_prob_raw, h_pred.text_attribute_prob_raw), 6)
            type_probs = {
                "face_swap": round(h_pred.face_swap_prob_raw, 6),
                "face_attribute": round(h_pred.face_attribute_prob_raw, 6),
                "text_swap": round(h_pred.text_swap_prob_raw, 6),
                "text_attribute": round(h_pred.text_attribute_prob_raw, 6),
            }
            bbox_xyxy = [round(v, 2) for v in h_pred.predicted_bbox_xyxy]
            bbox_norm = [round(v, 6) for v in h_pred.predicted_bbox_norm_xyxy]
            manip_tokens = h_pred.predicted_manipulated_tokens
            status["overall_manipulation"] = "ok"
            status["visual_manipulation"] = "ok"
            status["textual_manipulation"] = "ok"

        return StageAInferenceOutput(
            sample_id=sample_id,
            manipulation_prob_raw=manip_prob,
            synthetic_image_prob_raw=syn_prob,
            clip_cosine_similarity=cos_sim,
            visual_manipulation_prob_raw=vis_prob,
            textual_manipulation_prob_raw=txt_prob,
            image_text_mismatch_prob_raw=mismatch_prob,
            manipulation_type_probs=type_probs,
            predicted_bbox_xyxy=bbox_xyxy,
            predicted_bbox_norm_xyxy=bbox_norm,
            predicted_manipulated_tokens=manip_tokens,
            model_status=status,
            calibrated_confidence=None,
            verdict=None,
            explanation=None,
            metadata={
                "stage": "A",
                "preset": self.preset,
                "dgm4_candidate": self.candidate_name,
                "synthetic_candidate": self.synthetic_candidate,
                "consistency_candidate": self.consistency_candidate,
                "hammer_preprocess": "resize_256x256_bicubic_albef_norm",
                "ufd_preprocess": "center_crop_224_no_resize",
                "ufd_feature_normalization": "l2_normalized",
                "synthetic_origin_independent_of_caption": True,
                "requires_stage_b_calibration": True,
                "normalized_caption": clean_cap if has_valid_txt else None,
            },
        )

    @torch.inference_mode()
    def predict(
        self,
        image: str | Path | Image.Image | None,
        caption: str | None,
        sample_id: str | None = None,
    ) -> StageAInferenceOutput:
        """Run independent specialist assessments for a single image-caption input."""
        pil_img, img_err = self._try_coerce_pil(image)
        clean_cap = normalize_caption(caption)
        if self.preset == "phase_a7":
            return self._predict_phase_a7(pil_img, img_err, clean_cap, sample_id)
        has_valid_img = pil_img is not None
        has_valid_txt = bool(clean_cap)

        status: dict[str, str] = {"clip_backbone": self.load_status["clip_backbone"]}
        if "deberta_backbone" in self.load_status:
            status["deberta_backbone"] = self.load_status["deberta_backbone"]

        syn_prob: float | None = None
        vis_prob: float | None = None
        txt_prob: float | None = None
        manip_prob: float | None = None
        mismatch_prob: float | None = None
        cos_sim: float | None = None

        img_norm_np: np.ndarray | None = None
        txt_norm_np: np.ndarray | None = None
        deb_norm_np: np.ndarray | None = None

        if self.backbone is None:
            for k in ("synthetic_image", "visual_manipulation", "textual_manipulation", "overall_manipulation", "image_text_consistency", "clip_cosine"):
                status[k] = "unavailable:clip_backbone_missing"
        else:
            # Image-only branches
            if not has_valid_img:
                status["synthetic_image"] = f"skipped:{img_err}"
                status["visual_manipulation"] = f"skipped:{img_err}"
            else:
                assert pil_img is not None
                ufd_t = self.ufd_transform(pil_img).unsqueeze(0)
                ufd_raw, ufd_norm = self.backbone.encode_image_tensors(ufd_t)
                if self.ufd_head is not None:
                    syn_prob = round(float(self.ufd_head.predict_proba(ufd_raw).item()), 6)
                    status["synthetic_image"] = "ok"
                elif self.syn_a6_model is not None:
                    x_syn = ufd_norm.detach().cpu().numpy().astype(np.float32)
                    if self.syn_a6_mean is not None and self.syn_a6_scale is not None:
                        s_arr = np.where(self.syn_a6_scale == 0.0, 1.0, self.syn_a6_scale)
                        x_syn = ((x_syn - self.syn_a6_mean) / s_arr).astype(np.float32)
                    syn_prob = round(float(self.syn_a6_model.predict_proba(torch.tensor(x_syn, dtype=torch.float32, device=self.device)).item()), 6)
                    status["synthetic_image"] = "ok"
                else:
                    status["synthetic_image"] = self.load_status["synthetic_image"]

                mm_t = self.mm_transform(pil_img).unsqueeze(0)
                _, img_norm_t = self.backbone.encode_image_tensors(mm_t)
                img_norm_np = img_norm_t.detach().cpu().numpy().astype(np.float32)
                if self.aux_visual_head is not None:
                    vis_prob = round(float(self.aux_visual_head.predict_proba(img_norm_np)[:, 1][0]), 6)
                    status["visual_manipulation"] = "ok"
                else:
                    status["visual_manipulation"] = self.load_status["visual_manipulation"]

            # Text-only branch
            if not has_valid_txt:
                status["textual_manipulation"] = "skipped:missing_or_empty_caption"
            else:
                _, txt_norm_t = self.backbone.encode_texts([clean_cap])
                txt_norm_np = txt_norm_t.detach().cpu().numpy().astype(np.float32)
                if self.deberta_frozen_model is not None:
                    deb_norm_np = self._encode_deberta_frozen(clean_cap)

                if self.aux_textual_head is not None:
                    txt_prob = round(float(self.aux_textual_head.predict_proba(txt_norm_np)[:, 1][0]), 6)
                    status["textual_manipulation"] = "ok"
                elif self.deberta_ft_head is not None and self.deberta_tokenizer is not None:
                    words = clean_cap.split()
                    enc = self.deberta_tokenizer([words], is_split_into_words=True, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
                    ids = enc["input_ids"].to(self.device)
                    mask = enc["attention_mask"].to(self.device)
                    with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda"), dtype=torch.float16):
                        slgt, _ = self.deberta_ft_head(ids, mask)
                    txt_prob = round(float(torch.sigmoid(slgt.float()).item()), 6)
                    status["textual_manipulation"] = "ok"
                elif self.deberta_mlp_model is not None and deb_norm_np is not None:
                    xd = deb_norm_np
                    if self.deberta_mlp_mean is not None and self.deberta_mlp_scale is not None:
                        xd = ((xd - self.deberta_mlp_mean) / np.where(self.deberta_mlp_scale == 0.0, 1.0, self.deberta_mlp_scale)).astype(np.float32)
                    txt_prob = round(float(self.deberta_mlp_model.predict_proba(torch.tensor(xd, dtype=torch.float32, device=self.device)).item()), 6)
                    status["textual_manipulation"] = "ok"
                else:
                    status["textual_manipulation"] = self.load_status.get("textual_manipulation", "unavailable")

            # Cross-modal branches
            if img_norm_np is not None and txt_norm_np is not None:
                cos_sim = round(float(np.sum(img_norm_np * txt_norm_np)), 6)
                status["clip_cosine"] = "ok"
                manip_prob, status["overall_manipulation"] = self._predict_dgm4_manipulation_single(
                    img_norm_np, txt_norm_np, deb_norm_np, cos_sim
                )
                mismatch_prob, status["image_text_consistency"] = self._predict_consistency_mismatch_single(
                    img_norm_np, txt_norm_np, cos_sim
                )
            else:
                reason = img_err if not has_valid_img else "missing_or_empty_caption"
                status["clip_cosine"] = f"skipped:{reason}"
                status["overall_manipulation"] = f"skipped:{reason}"
                status["image_text_consistency"] = f"skipped:{reason}"

        return StageAInferenceOutput(
            sample_id=sample_id,
            manipulation_prob_raw=manip_prob,
            synthetic_image_prob_raw=syn_prob,
            clip_cosine_similarity=cos_sim,
            visual_manipulation_prob_raw=vis_prob,
            textual_manipulation_prob_raw=txt_prob,
            image_text_mismatch_prob_raw=mismatch_prob,
            model_status=status,
            calibrated_confidence=None,
            verdict=None,
            explanation=None,
            metadata={
                "stage": "A",
                "preset": self.preset,
                "dgm4_candidate": self.candidate_name,
                "synthetic_candidate": self.synthetic_candidate,
                "textual_candidate": self.textual_candidate,
                "consistency_candidate": self.consistency_candidate,
                "multimodal_preprocess": "clip_crop",
                "ufd_preprocess": "center_crop_224_no_resize",
                "ufd_feature_normalization": "raw_unnormalized" if self.synthetic_candidate == "Frozen_UniversalFakeDetect" else "l2_normalized",
                "dgm4_feature_normalization": "l2_normalized",
                "synthetic_origin_independent_of_caption": True,
                "visual_manipulation_independent_of_caption": True,
                "textual_manipulation_independent_of_image": True,
                "requires_stage_b_calibration": True,
                "normalized_caption": clean_cap if has_valid_txt else None,
            },
        )

    def predict_batch(
        self,
        images: list[str | Path | Image.Image | None],
        captions: list[str | None],
        sample_ids: list[str | None] | None = None,
    ) -> list[StageAInferenceOutput]:
        """Run independent Stage A/A6 specialist assessments across a list of pairs."""
        if len(images) != len(captions):
            raise ValueError(f"Mismatched batch sizes: {len(images)} images vs {len(captions)} captions.")
        if sample_ids is None:
            sample_ids = [None] * len(images)
        elif len(sample_ids) != len(images):
            raise ValueError(f"Mismatched sample_ids length: {len(sample_ids)} vs {len(images)}.")
        return [self.predict(im, cap, sid) for im, cap, sid in zip(images, captions, sample_ids)]
