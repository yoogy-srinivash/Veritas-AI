"""Frozen CLIP ViT-L/14 backbone wrapper.

Provides a lightweight, reproducible interface for extracting image and text
embeddings from ``openai/clip-vit-large-patch14`` with all encoder weights frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


@dataclass(frozen=True)
class CLIPFeatureBatch:
    """Container for raw and L2-normalized CLIP embeddings."""

    image_embeds_raw: torch.Tensor
    image_embeds_norm: torch.Tensor
    text_embeds_raw: torch.Tensor | None = None
    text_embeds_norm: torch.Tensor | None = None


class FrozenCLIPBackbone:
    """Shared frozen CLIP ViT-L/14 vision-language encoder."""

    MODEL_ID = "openai/clip-vit-large-patch14"
    EMBEDDING_DIM = 768
    MAX_TEXT_TOKENS = 77

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | torch.device | None = None,
        cache_dir: str | Path | None = None,
        use_fp16: bool = True,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        dtype = torch.float16 if self.use_fp16 else torch.float32

        cache_str = str(cache_dir) if cache_dir else None
        self.processor = CLIPProcessor.from_pretrained(
            model_id,
            cache_dir=cache_str,
            local_files_only=local_files_only,
        )
        self.model = CLIPModel.from_pretrained(
            model_id,
            cache_dir=cache_str,
            dtype=dtype,
            local_files_only=local_files_only,
        )
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def count_tokens(self, texts: Iterable[str]) -> list[int]:
        """Return exact CLIP token lengths (including BOS/EOS) without truncation."""
        tokenizer = self.processor.tokenizer
        encoded = tokenizer(list(texts), truncation=False, padding=False)
        return [len(ids) for ids in encoded["input_ids"]]

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode PIL RGB images into raw and L2-normalized 768-dim CLIP embeddings."""
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(
            device=self.device,
            dtype=torch.float16 if self.use_fp16 else torch.float32,
        )
        raw = self.model.get_image_features(pixel_values=pixel_values)
        if not isinstance(raw, torch.Tensor):
            raw = raw.pooler_output
        raw_fp32 = raw.float()
        norm_fp32 = F.normalize(raw_fp32, p=2, dim=-1)
        return raw_fp32, norm_fp32

    @torch.inference_mode()
    def encode_image_tensors(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode pre-normalized image tensors (B, 3, 224, 224) into raw and normalized features."""
        pv = pixel_values.to(
            device=self.device,
            dtype=torch.float16 if self.use_fp16 else torch.float32,
        )
        raw = self.model.get_image_features(pixel_values=pv)
        if not isinstance(raw, torch.Tensor):
            raw = raw.pooler_output
        raw_fp32 = raw.float()
        norm_fp32 = F.normalize(raw_fp32, p=2, dim=-1)
        return raw_fp32, norm_fp32

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode captions into raw and L2-normalized 768-dim CLIP embeddings."""
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.MAX_TEXT_TOKENS,
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        raw = self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        if not isinstance(raw, torch.Tensor):
            raw = raw.pooler_output
        raw_fp32 = raw.float()
        norm_fp32 = F.normalize(raw_fp32, p=2, dim=-1)
        return raw_fp32, norm_fp32

    @torch.inference_mode()
    def encode_pair(self, images: list[Image.Image], texts: list[str]) -> CLIPFeatureBatch:
        """Encode matched batches of images and captions."""
        if len(images) != len(texts):
            raise ValueError(f"Mismatched batch lengths: {len(images)} images vs {len(texts)} texts")
        img_raw, img_norm = self.encode_images(images)
        txt_raw, txt_norm = self.encode_texts(texts)
        return CLIPFeatureBatch(
            image_embeds_raw=img_raw,
            image_embeds_norm=img_norm,
            text_embeds_raw=txt_raw,
            text_embeds_norm=txt_norm,
        )
