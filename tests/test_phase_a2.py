"""Phase A2 automated regression tests: UFD isolation, preprocessing variants, pilot caches, and fusion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import get_project_root, load_config
from src.data.dataset import load_frozen_manifest
from src.data.embeddings import compute_cache_key, load_cached_embeddings
from src.data.preprocess import (
    CLIP_MEAN,
    CLIP_STD,
    build_multimodal_image_transform,
    build_ufd_image_transform,
    resize_and_pad_square,
)
from src.models.classifiers import (
    FeatureFusionMLP,
    build_fusion_features,
    load_fusion_checkpoint,
    save_fusion_checkpoint,
)
from src.models.ufd_detector import UniversalFakeDetectHead


def test_ufd_and_multimodal_pathways_remain_isolated() -> None:
    """Regression test ensuring UFD CenterCrop(224) and multimodal Resize/Pad paths differ as required."""
    # Wide 400x250 image with distinct left/right regions
    arr = np.zeros((250, 400, 3), dtype=np.uint8)
    arr[:, :100, 0] = 255  # red left stripe cropped out by CenterCrop(224)
    arr[:, 100:300, 1] = 200
    img = Image.fromarray(arr, mode="RGB")

    ufd_t = build_ufd_image_transform()(img)
    clip_crop_t = build_multimodal_image_transform("clip_crop")(img)
    pad_t = build_multimodal_image_transform("pad_square")(img)

    assert ufd_t.shape == (3, 224, 224)
    assert clip_crop_t.shape == (3, 224, 224)
    assert pad_t.shape == (3, 224, 224)

    # UFD does not resize 400x250 before CenterCrop(224), so it must differ from clip_crop and pad_square
    assert not torch.allclose(ufd_t, clip_crop_t)
    assert not torch.allclose(ufd_t, pad_t)
    assert not torch.allclose(clip_crop_t, pad_t)

    # Verify sub-224px UFD CenterCrop zero-padding before CLIP normalization
    small = Image.new("RGB", (207, 193), (128, 128, 128))
    small_ufd = build_ufd_image_transform()(small)
    assert small_ufd.shape == (3, 224, 224)
    # Top-left corner (0, 0) was zero-padded before normalization -> (0 - mean) / std
    expected_corner_r = (0.0 - CLIP_MEAN[0]) / CLIP_STD[0]
    assert np.isclose(float(small_ufd[0, 0, 0].item()), expected_corner_r, atol=1e-4)

    # Verify UFD linear head requires unnormalized (not L2-normalized) 768-d features
    weights_path = get_project_root() / "checkpoints" / "ufd_fc_weights.pth"
    if weights_path.exists():
        head = UniversalFakeDetectHead.from_pretrained(weights_path, device="cpu")
        raw_feat = torch.randn(2, 768) * 18.0
        norm_feat = torch.nn.functional.normalize(raw_feat, p=2, dim=-1)
        assert not torch.allclose(head(raw_feat), head(norm_feat))


def test_pad_square_preserves_aspect_ratio_and_full_content() -> None:
    img = Image.new("RGB", (400, 200), (255, 0, 0))
    padded = resize_and_pad_square(img, size=224)
    assert padded.size == (224, 224)
    # Center row (y=112) must remain red content; top row (y=5) must be neutral padding
    assert padded.getpixel((112, 112)) == (255, 0, 0)
    assert padded.getpixel((112, 5)) != (255, 0, 0)


def test_build_fusion_features_dimensions_and_cosine() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=(5, 768)).astype(np.float32)
    b = rng.normal(size=(5, 768)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    feats = build_fusion_features(a, b)
    assert feats.shape == (5, 3073)
    expected_cos = np.sum(a * b, axis=1)
    assert np.allclose(feats[:, -1], expected_cos, atol=1e-6)


def test_cache_key_changes_when_config_changes() -> None:
    k1 = compute_cache_key("abc", "openai/clip-vit-large-patch14", "clip_crop", "l2_normalized", "fp16")
    k2 = compute_cache_key("abc", "openai/clip-vit-large-patch14", "pad_square", "l2_normalized", "fp16")
    k3 = compute_cache_key("def", "openai/clip-vit-large-patch14", "clip_crop", "l2_normalized", "fp16")
    assert len({k1, k2, k3}) == 3


def test_fusion_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = FeatureFusionMLP(input_dim=3073, hidden_dims=(256, 64), dropout=0.25)
    model.eval()
    x = torch.randn(4, 3073)
    with torch.no_grad():
        p_before = model.predict_proba(x)

    ckpt = tmp_path / "m1.pt"
    save_fusion_checkpoint(model, ckpt, metadata={"test": True})
    reloaded, payload = load_fusion_checkpoint(ckpt, device="cpu")
    assert payload["class_mapping"] == {"0": "orig", "1": "manipulated"}
    with torch.no_grad():
        p_after = reloaded.predict_proba(x)
    assert torch.allclose(p_before, p_after, atol=1e-7)


def test_pilot_manifests_and_cached_embeddings_alignment() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    pilot_meta_path = manifests_dir / "pilot_manifest_metadata_v1.json"
    cache_manifest_path = Path(cfg["resolved_paths"]["reports"]) / "embedding_cache_manifest.json"
    if not pilot_meta_path.exists() or not cache_manifest_path.exists():
        pytest.skip("Pilot manifests or embedding caches not yet generated.")

    pilot_df = load_frozen_manifest(manifests_dir / "pilot_train_v1.csv")
    cal_df = load_frozen_manifest(manifests_dir / "pilot_cal_reserved_v1.csv")
    val_df = load_frozen_manifest(manifests_dir / "dgm4_val_dgm4_v1.csv")
    test_df = load_frozen_manifest(manifests_dir / "dgm4_test_dgm4_v1.csv")

    p_grp = set(pilot_df["content_group_id"])
    c_grp = set(cal_df["content_group_id"])
    e_grp = set(val_df["content_group_id"]) | set(test_df["content_group_id"])
    assert len(p_grp & c_grp) == 0
    assert len(p_grp & e_grp) == 0
    assert len(c_grp & e_grp) == 0

    with open(cache_manifest_path, "r", encoding="utf-8") as f:
        cache_manifest = json.load(f)
    for entry in cache_manifest["caches"]:
        expected = pilot_df["sample_id"].astype(str).tolist() if "pilot_train" in entry["split_tag"] else val_df["sample_id"].astype(str).tolist()
        loaded = load_cached_embeddings(entry["npz_path"], expected_sample_ids=expected)
        assert loaded["image_embeds_norm"].shape == (len(expected), 768)
        assert loaded["text_embeds_norm"].shape == (len(expected), 768)
