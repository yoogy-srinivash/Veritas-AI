"""Phase A1 automated tests for deduplication, preprocessing, manifests, and alignment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import get_project_root, load_config
from src.data.dataset import load_frozen_manifest, verify_manifest_checksums
from src.data.dedup import (
    assert_zero_leakage,
    assign_connected_content_groups,
    check_cross_split_leakage,
    compute_file_sha256,
    compute_image_phash,
)
from src.data.preprocess import bbox_center_crop_retention, inspect_image_file, load_rgb_image, normalize_caption
from src.data.schema import UNKNOWN, UnifiedManifestRecord


def test_caption_normalization_preserves_semantics() -> None:
    raw = "<b>President</b>   did NOT visit &amp; sign the $100M bill on Nov. 25, 2026!  "
    norm = normalize_caption(raw)
    assert "NOT" in norm
    assert "$100M" in norm
    assert "Nov. 25, 2026!" in norm
    assert "&amp;" not in norm
    assert "<b>" not in norm
    assert "  " not in norm


def test_image_validation_and_rgba_handling(tmp_path: Path) -> None:
    p = tmp_path / "alpha.png"
    img = Image.new("RGBA", (300, 200), (10, 20, 30, 128))
    img.save(p)

    stats = inspect_image_file(p)
    assert stats.exists and stats.decodable
    assert stats.has_alpha is True
    assert stats.width == 300 and stats.height == 200

    rgb = load_rgb_image(p)
    assert rgb.mode == "RGB"
    assert rgb.size == (300, 200)

    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not an image")
    bad_stats = inspect_image_file(bad)
    assert bad_stats.exists and not bad_stats.decodable


def test_bbox_center_crop_retention() -> None:
    # Center box in square image -> 1.0 retention
    assert bbox_center_crop_retention([80, 80, 140, 140], 224, 224) == 1.0
    # Extreme left box in wide 600x200 image -> cropped out by CenterCrop(224)
    assert bbox_center_crop_retention([0, 20, 80, 120], 600, 200) == 0.0


def test_connected_grouping_and_leakage_assertion(tmp_path: Path) -> None:
    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.jpg"
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[20:80, 30:90, :] = 200
    Image.fromarray(arr).save(p1)
    Image.fromarray(arr).save(p2)

    sha1 = compute_file_sha256(p1)
    ph1 = compute_image_phash(p1)
    sha2 = compute_file_sha256(p2)
    ph2 = compute_image_phash(p2)

    r1 = UnifiedManifestRecord(
        sample_id="s1",
        dataset_source="DGM4",
        dataset_version="v1",
        image_path="a.jpg",
        caption="Same caption example for leakage test.",
        original_image_id="100",
        original_caption_id="100",
        content_group_id="g1",
        image_origin_label=0,
        visual_manipulation_label=0,
        textual_manipulation_label=0,
        overall_manipulation_label=0,
        image_text_consistency_label=UNKNOWN,
        manipulation_category="orig",
        generator_name="real:bbc",
        image_sha256=sha1,
        perceptual_hash=ph1,
        split="train",
    )
    r2 = UnifiedManifestRecord(
        sample_id="s2",
        dataset_source="DGM4",
        dataset_version="v1",
        image_path="b.jpg",
        caption="Different caption on identical image.",
        original_image_id="200",
        original_caption_id="200",
        content_group_id="g2",
        image_origin_label=UNKNOWN,
        visual_manipulation_label=1,
        textual_manipulation_label=0,
        overall_manipulation_label=1,
        image_text_consistency_label=UNKNOWN,
        manipulation_category="face_swap",
        generator_name="simswap",
        image_sha256=sha2,
        perceptual_hash=ph2,
        split="test",
    )

    assign_connected_content_groups([r1, r2])
    assert r1.content_group_id == r2.content_group_id
    rep = check_cross_split_leakage([r1, r2])
    assert rep["leakage_free"] is False
    with pytest.raises(AssertionError):
        assert_zero_leakage([r1, r2])


def test_frozen_dgm4_manifests_integrity_and_alignment() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    meta_path = manifests_dir / "manifest_metadata_v1.json"
    if not meta_path.exists():
        pytest.skip("Frozen manifests not yet built.")

    checksum_ok = verify_manifest_checksums(meta_path)
    assert all(checksum_ok.values()), f"Checksum mismatch: {checksum_ok}"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    img_root = get_project_root() / meta["image_root_relative"]
    all_records: list[UnifiedManifestRecord] = []
    seen_ids: set[str] = set()

    for sp in ("train", "val", "test"):
        df = load_frozen_manifest(manifests_dir / f"dgm4_{sp}_{meta['manifest_version']}.csv")
        assert len(df) == meta["split_counts"][sp]
        assert not df["caption"].isna().any()
        assert (df["caption"].astype(str).str.len() > 0).all()

        for _, row in df.iterrows():
            sid = str(row["sample_id"])
            assert sid not in seen_ids
            seen_ids.add(sid)
            assert (img_root / str(row["image_path"])).is_file(), f"Missing image: {row['image_path']}"

            all_records.append(
                UnifiedManifestRecord(
                    sample_id=sid,
                    dataset_source=str(row["dataset_source"]),
                    dataset_version=str(row["dataset_version"]),
                    image_path=str(row["image_path"]),
                    caption=str(row["caption"]),
                    original_image_id=str(row["original_image_id"]),
                    original_caption_id=str(row["original_caption_id"]),
                    content_group_id=str(row["content_group_id"]),
                    image_origin_label=UNKNOWN if str(row["image_origin_label"]) == UNKNOWN else int(row["image_origin_label"]),
                    visual_manipulation_label=int(row["visual_manipulation_label"]),
                    textual_manipulation_label=int(row["textual_manipulation_label"]),
                    overall_manipulation_label=int(row["overall_manipulation_label"]),
                    image_text_consistency_label=UNKNOWN if str(row["image_text_consistency_label"]) == UNKNOWN else int(row["image_text_consistency_label"]),
                    manipulation_category=str(row["manipulation_category"]),
                    generator_name=str(row["generator_name"]),
                    image_sha256=str(row["image_sha256"]),
                    perceptual_hash=str(row["perceptual_hash"]),
                    split=sp,
                )
            )

    assert_zero_leakage(all_records)
