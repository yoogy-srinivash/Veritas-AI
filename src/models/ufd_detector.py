"""UniversalFakeDetect specialist synthetic-image linear head.

Mirrors the official ``WisconsinAIVision/UniversalFakeDetect`` architecture:
a linear classifier ``nn.Linear(768, 1)`` applied to *unnormalized* CLIP
ViT-L/14 image embeddings. Output probability ``sigmoid(logit)`` corresponds
to P(synthetic / AI-generated) where class 0 = real and class 1 = fake.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class UniversalFakeDetectHead(nn.Module):
    """Pretrained linear classification head for UniversalFakeDetect (CLIP:ViT-L/14)."""

    EMBEDDING_DIM = 768

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(self.EMBEDDING_DIM, 1)

    def forward(self, raw_clip_image_features: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(B, 1)`` from unnormalized 768-dim CLIP image features."""
        return self.fc(raw_clip_image_features)

    @torch.no_grad()
    def predict_proba(self, raw_clip_image_features: torch.Tensor) -> torch.Tensor:
        """Return P(synthetic) in ``[0, 1]`` of shape ``(B,)``."""
        logits = self.forward(raw_clip_image_features).squeeze(-1)
        return torch.sigmoid(logits)

    @classmethod
    def from_pretrained(
        cls,
        weights_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "UniversalFakeDetectHead":
        """Load official ``fc_weights.pth`` checkpoint and validate parameter shapes."""
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"UniversalFakeDetect weights not found at: {path}")

        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        expected_keys = {"weight", "bias"}
        if set(state_dict.keys()) != expected_keys:
            raise ValueError(f"Unexpected UniversalFakeDetect state_dict keys: {set(state_dict.keys())}")
        if tuple(state_dict["weight"].shape) != (1, cls.EMBEDDING_DIM):
            raise ValueError(f"Unexpected weight shape: {tuple(state_dict['weight'].shape)}")
        if tuple(state_dict["bias"].shape) != (1,):
            raise ValueError(f"Unexpected bias shape: {tuple(state_dict['bias'].shape)}")

        head = cls()
        head.fc.load_state_dict(state_dict)
        head.to(device)
        head.eval()
        for p in head.parameters():
            p.requires_grad = False
        return head
