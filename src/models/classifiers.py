"""Lightweight trainable classification and feature-fusion heads for Stage A."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def build_fusion_features(
    image_embeds_norm: np.ndarray | torch.Tensor,
    text_embeds_norm: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Build 3,073-dim multimodal interaction features from L2-normalized CLIP embeddings.

    Concatenates: ``[e_I, e_T, |e_I - e_T|, e_I * e_T, cos(e_I, e_T)]``.
    """
    if isinstance(image_embeds_norm, torch.Tensor):
        img = image_embeds_norm.detach().cpu().numpy().astype(np.float32)
    else:
        img = np.asarray(image_embeds_norm, dtype=np.float32)

    if isinstance(text_embeds_norm, torch.Tensor):
        txt = text_embeds_norm.detach().cpu().numpy().astype(np.float32)
    else:
        txt = np.asarray(text_embeds_norm, dtype=np.float32)

    if img.shape != txt.shape or img.ndim != 2 or img.shape[1] != 768:
        raise ValueError(f"Expected (N, 768) normalized embeddings, got {img.shape} and {txt.shape}")

    diff = np.abs(img - txt)
    prod = img * txt
    cos = np.sum(img * txt, axis=1, keepdims=True)
    return np.concatenate([img, txt, diff, prod, cos], axis=1).astype(np.float32)


class FeatureFusionMLP(nn.Module):
    """Compact regularized MLP for feature-level multimodal fusion (M1)."""

    INPUT_DIM = 3073

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dims: tuple[int, ...] = (256, 64),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        in_d = input_dim
        for h_d in self.hidden_dims:
            layers.append(nn.Linear(in_d, h_d))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(self.dropout))
            in_d = h_d
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw binary logits of shape ``(B,)`` where class 1 = manipulated."""
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return P(manipulated) in ``[0, 1]``."""
        return torch.sigmoid(self.forward(x))


def save_fusion_checkpoint(
    model: FeatureFusionMLP,
    checkpoint_path: str | Path,
    metadata: dict[str, Any],
) -> None:
    """Save compact fusion checkpoint with architecture config, class ordering, and metadata."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "arch": {
            "input_dim": model.input_dim,
            "hidden_dims": list(model.hidden_dims),
            "dropout": model.dropout,
        },
        "class_mapping": {"0": "orig", "1": "manipulated"},
        "metadata": metadata,
    }
    torch.save(payload, path)


def load_fusion_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[FeatureFusionMLP, dict[str, Any]]:
    """Reload a saved ``FeatureFusionMLP`` checkpoint deterministically in eval mode."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch = payload["arch"]
    model = FeatureFusionMLP(
        input_dim=int(arch["input_dim"]),
        hidden_dims=tuple(int(x) for x in arch["hidden_dims"]),
        dropout=float(arch["dropout"]),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
