"""Inference-only adapter for the official pretrained HAMMER model.

Wraps ``third_party/MultiModal-DeepFake`` (``rshaojimmy/MultiModal-DeepFake``)
without modifying upstream source files, providing:
- Exact ``256x256`` bicubic resize and ALBEF/CLIP normalization used by HAMMER.
- Exact ``bert-base-uncased`` tokenization with trailing ``[SEP]`` stripped
  (matching upstream ``test.py:text_input_adjust``).
- Inference-only forward pass (``is_train=False``, no ground-truth labels,
  bounding boxes, or manipulated-token positions passed).
- Outputs: binary manipulation probability, 4-way manipulation-type
  probabilities (``face_swap``, ``face_attribute``, ``text_swap``,
  ``text_attribute``), predicted manipulated image bounding box in both
  normalized ``[0, 1]`` and original pixel ``xyxy`` coordinates, and
  word-aligned manipulated text token predictions.
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import configure_local_caches, get_project_root, load_config
from src.data.preprocess import load_rgb_image, normalize_caption

HAMMER_DEFAULT_CONFIG: dict[str, Any] = {
    "image_res": 256,
    "vision_width": 768,
    "embed_dim": 256,
    "temp": 0.07,
    "queue_size": 65536,
    "momentum": 0.995,
    "max_words": 50,
    "label_smoothing": 0.0,
}

MANIPULATION_TYPE_NAMES = (
    "face_swap",
    "face_attribute",
    "text_swap",
    "text_attribute",
)

INFERENCE_REQUIRED_PREFIXES = (
    "visual_encoder.",
    "text_encoder.",
    "itm_head.",
    "cls_head.",
    "bbox_head.",
    "it_cross_attn.",
    "aggregator.",
    "vision_proj.",
    "text_proj.",
)


def _import_hammer_classes():
    """Import upstream HAMMER and box_ops with transformers>=4.20 shims."""
    root = get_project_root()
    repo_dir = str(root / "third_party" / "MultiModal-DeepFake")
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    import transformers.file_utils as fu
    import transformers.modeling_utils as mu
    import transformers.pytorch_utils as pu

    for fn_name in (
        "apply_chunking_to_forward",
        "find_pruneable_heads_and_indices",
        "prune_linear_layer",
    ):
        if not hasattr(mu, fn_name) and hasattr(pu, fn_name):
            setattr(mu, fn_name, getattr(pu, fn_name))

    # Upstream models/xbert.py uses transformers==4.8.1 docstring decorator args.
    fu.add_code_sample_docstrings = lambda *args, **kwargs: (lambda fn: fn)

    from models import box_ops
    from models.HAMMER import HAMMER

    return HAMMER, box_ops


@dataclass
class HAMMERPrediction:
    """Structured inference output from pretrained HAMMER."""

    manipulation_prob_raw: float
    face_swap_prob_raw: float
    face_attribute_prob_raw: float
    text_swap_prob_raw: float
    text_attribute_prob_raw: float
    predicted_bbox_norm_xyxy: list[float]
    predicted_bbox_xyxy: list[float]
    predicted_manipulated_tokens: list[dict[str, Any]] = field(default_factory=list)
    word_token_scores: list[dict[str, Any]] = field(default_factory=list)
    raw_logits: dict[str, Any] = field(default_factory=dict)


def build_hammer_image_transform(image_res: int = 256) -> transforms.Compose:
    """Build exact evaluation image transform from MultiModal-DeepFake."""
    normalize = transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
    return transforms.Compose(
        [
            transforms.Resize((image_res, image_res), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _strip_sep_and_pad(text_input: Any, device: torch.device) -> Any:
    """Reproduce upstream test.py:text_input_adjust without ground-truth labels."""
    input_ids_no_sep = [x[:-1] for x in text_input.input_ids]
    attn_no_sep = [x[:-1] for x in text_input.attention_mask]
    max_len = max(len(x) for x in input_ids_no_sep)
    input_ids_padded = [x + [0] * (max_len - len(x)) for x in input_ids_no_sep]
    attn_padded = [x + [0] * (max_len - len(x)) for x in attn_no_sep]

    text_input.input_ids = torch.LongTensor(input_ids_padded).to(device)
    text_input.attention_mask = torch.LongTensor(attn_padded).to(device)
    return text_input


class HAMMERAdapter:
    """Clean inference adapter for official pretrained HAMMER."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        cfg: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
        use_fp16_on_cuda: bool = True,
        local_files_only: bool = False,
        token_threshold: float = 0.5,
    ) -> None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.cfg = cfg or load_config()
        configure_local_caches(self.cfg)
        self.root = get_project_root()

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_fp16 = bool(use_fp16_on_cuda and self.device.type == "cuda")
        self.token_threshold = float(token_threshold)

        ckpt_dir = self.root / self.cfg["paths"]["checkpoints"]
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else (ckpt_dir / "HAMMER_checkpoint_best.pth")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Official HAMMER checkpoint not found at {self.checkpoint_path}"
            )

        repo_dir = self.root / "third_party" / "MultiModal-DeepFake"
        hammer_cfg = dict(HAMMER_DEFAULT_CONFIG)
        hammer_cfg["bert_config"] = str(repo_dir / "configs" / "config_bert.json")
        self.hammer_cfg = hammer_cfg

        HAMMER, box_ops = _import_hammer_classes()
        self._box_ops = box_ops

        from transformers import BertTokenizerFast

        hf_cache = str(self.root / self.cfg["paths"]["hf_cache"])
        self.tokenizer = BertTokenizerFast.from_pretrained(
            "bert-base-uncased",
            cache_dir=hf_cache,
            local_files_only=local_files_only,
        )
        args = types.SimpleNamespace(text_encoder="bert-base-uncased")
        self.model = HAMMER(
            args=args,
            config=hammer_cfg,
            text_encoder="bert-base-uncased",
            tokenizer=self.tokenizer,
            init_deit=False,
        )

        raw_ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unexpected HAMMER checkpoint structure in {self.checkpoint_path}")

        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        missing_inference = [
            k for k in missing_keys if k.startswith(INFERENCE_REQUIRED_PREFIXES)
        ]
        if missing_inference:
            raise RuntimeError(
                f"HAMMER checkpoint missing inference-critical weights: {missing_inference[:10]}"
            )

        self.load_info = {
            "checkpoint_path": str(self.checkpoint_path),
            "missing_keys_count": len(missing_keys),
            "unexpected_keys_count": len(unexpected_keys),
            "missing_inference_keys": missing_inference,
        }
        self.transform = build_hammer_image_transform(image_res=hammer_cfg["image_res"])
        self.model.eval()
        self.model.to(self.device)

    def to(self, device: str | torch.device) -> "HAMMERAdapter":
        """Move HAMMER model between CPU and CUDA (useful for 6 GB VRAM offloading)."""
        self.device = torch.device(device)
        self.use_fp16 = bool(self.use_fp16 and self.device.type == "cuda")
        self.model.to(self.device)
        return self

    def _align_word_token_scores(
        self,
        caption_words: list[str],
        word_ids: list[int | None],
        subword_probs: list[float],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Aggregate subword manipulation probabilities onto original words."""
        per_word: dict[int, list[float]] = {}
        for idx, wid in enumerate(word_ids):
            if wid is None or idx >= len(subword_probs):
                continue
            per_word.setdefault(int(wid), []).append(float(subword_probs[idx]))

        word_scores: list[dict[str, Any]] = []
        flagged: list[dict[str, Any]] = []
        for wid, word_text in enumerate(caption_words):
            probs = per_word.get(wid, [])
            if not probs:
                continue
            max_prob = float(max(probs))
            entry = {
                "word_index": wid,
                "word": word_text,
                "prob": max_prob,
                "mean_subword_prob": float(sum(probs) / len(probs)),
            }
            word_scores.append(entry)
            if max_prob >= self.token_threshold:
                flagged.append(entry)
        return flagged, word_scores

    @torch.inference_mode()
    def predict(self, image_input: str | Path | Image.Image, text: str) -> HAMMERPrediction:
        """Run inference-only HAMMER manipulation detection and grounding."""
        pil_img = (
            image_input.convert("RGB")
            if isinstance(image_input, Image.Image)
            else load_rgb_image(image_input)
        )
        orig_w, orig_h = pil_img.size
        image_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        clean_text = normalize_caption(text)
        if not clean_text:
            raise ValueError("Caption text must be non-empty for HAMMER inference.")

        # Truncate to max_words like upstream DGM4_Dataset.pre_caption
        words = clean_text.split(" ")[: self.hammer_cfg["max_words"]]
        truncated_text = " ".join(words)

        enc = self.tokenizer(
            [truncated_text],
            max_length=128,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        word_ids_no_cls_sep = enc.word_ids(0)[1:-1]
        enc = _strip_sep_and_pad(enc, self.device)

        if self.device.type == "cuda" and self.use_fp16:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits_rf, logits_multi, out_coord, logits_tok = self.model(
                    image_tensor,
                    label=None,
                    text=enc,
                    fake_image_box=None,
                    fake_text_pos=None,
                    is_train=False,
                )
        else:
            logits_rf, logits_multi, out_coord, logits_tok = self.model(
                image_tensor,
                label=None,
                text=enc,
                fake_image_box=None,
                fake_text_pos=None,
                is_train=False,
            )

        rf_probs = F.softmax(logits_rf.float(), dim=-1)[0]
        manip_prob = float(rf_probs[1].item())

        multi_probs = torch.sigmoid(logits_multi.float())[0].tolist()
        fs_prob, fa_prob, ts_prob, ta_prob = [float(x) for x in multi_probs]

        bbox_norm = (
            self._box_ops.box_cxcywh_to_xyxy(out_coord.float())[0]
            .clamp(0.0, 1.0)
            .tolist()
        )
        bbox_xyxy = [
            float(bbox_norm[0] * orig_w),
            float(bbox_norm[1] * orig_h),
            float(bbox_norm[2] * orig_w),
            float(bbox_norm[3] * orig_h),
        ]

        # logits_tok has shape (1, L-1, 2), aligned with tokens after [CLS]
        tok_probs_tensor = F.softmax(logits_tok.float(), dim=-1)[0, :, 1]
        subword_probs = [float(x) for x in tok_probs_tensor.tolist()]
        flagged_tokens, word_scores = self._align_word_token_scores(
            words, word_ids_no_cls_sep, subword_probs
        )

        return HAMMERPrediction(
            manipulation_prob_raw=manip_prob,
            face_swap_prob_raw=fs_prob,
            face_attribute_prob_raw=fa_prob,
            text_swap_prob_raw=ts_prob,
            text_attribute_prob_raw=ta_prob,
            predicted_bbox_norm_xyxy=[float(x) for x in bbox_norm],
            predicted_bbox_xyxy=bbox_xyxy,
            predicted_manipulated_tokens=flagged_tokens,
            word_token_scores=word_scores,
            raw_logits={
                "logits_real_fake": logits_rf.float()[0].tolist(),
                "logits_multicls": logits_multi.float()[0].tolist(),
            },
        )
