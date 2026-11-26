"""Reusable dataset loading utilities for frozen Phase A1 manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from torch.utils.data import Dataset

from src.data.preprocess import load_rgb_image, normalize_caption
from src.data.schema import UNKNOWN


def load_frozen_manifest(manifest_csv: str | Path) -> pd.DataFrame:
    """Load a frozen split manifest CSV preserving explicit string/int labels."""
    df = pd.read_csv(manifest_csv, dtype={"original_image_id": str, "original_caption_id": str, "content_group_id": str})
    if df["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample_id found in manifest: {manifest_csv}")
    return df


def verify_manifest_checksums(manifest_meta_json: str | Path) -> dict[str, bool]:
    """Verify SHA-256 integrity checksums of all frozen manifest files."""
    from src.data.dedup import compute_file_sha256

    meta_path = Path(manifest_meta_json)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    results: dict[str, bool] = {}
    for fname, expected_sha in meta.get("file_sha256", {}).items():
        fpath = meta_path.parent / fname
        actual = compute_file_sha256(fpath) if fpath.exists() else None
        results[fname] = (actual == expected_sha)
    return results


class DGM4ManifestDataset(Dataset):
    """PyTorch Dataset backed by a frozen DGM4 split manifest and portable root path."""

    def __init__(
        self,
        manifest_csv: str | Path,
        image_root: str | Path,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.df = load_frozen_manifest(manifest_csv).reset_index(drop=True)
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = self.image_root / str(row["image_path"])
        image = load_rgb_image(img_path)
        if self.transform is not None:
            image = self.transform(image)
        caption = normalize_caption(row["caption"])
        return {
            "sample_id": str(row["sample_id"]),
            "image": image,
            "caption": caption,
            "overall_manipulation_label": int(row["overall_manipulation_label"]),
            "visual_manipulation_label": int(row["visual_manipulation_label"]),
            "textual_manipulation_label": int(row["textual_manipulation_label"]),
            "image_origin_label": (
                UNKNOWN if str(row["image_origin_label"]) == UNKNOWN else int(row["image_origin_label"])
            ),
            "manipulation_category": str(row["manipulation_category"]),
            "content_group_id": str(row["content_group_id"]),
        }
