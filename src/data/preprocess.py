"""Image and text validation and deterministic preprocessing utilities."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_IMAGE_SIZE = 224
CLIP_MAX_TOKENS = 77
# Rounded CLIP pixel mean in uint8 RGB for neutral aspect-preserving padding
CLIP_PAD_RGB = (123, 117, 104)
SUPPORTED_MULTIMODAL_VARIANTS = ("clip_crop", "pad_square")

_WHITESPACE_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class ImageValidationStats:
    """Extracted metadata and integrity diagnostics for a single image file."""

    exists: bool
    decodable: bool
    error: str | None
    width: int | None
    height: int | None
    aspect_ratio: float | None
    image_format: str | None
    original_mode: str | None
    has_alpha: bool
    exif_orientation: int | None
    file_size_bytes: int | None
    has_jpeg_quantization: bool
    jpeg_qtable_mean: float | None


def load_rgb_image(image_path: str | Path) -> Image.Image:
    """Safely open an image, apply EXIF orientation, handle transparency, and return RGB."""
    with Image.open(image_path) as img:
        img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        return img.convert("RGB")


def inspect_image_file(image_path: str | Path) -> ImageValidationStats:
    """Validate image integrity and record non-semantic metadata for preprocessing/shortcut audits."""
    p = Path(image_path)
    if not p.is_file():
        return ImageValidationStats(
            exists=False,
            decodable=False,
            error="missing_file",
            width=None,
            height=None,
            aspect_ratio=None,
            image_format=None,
            original_mode=None,
            has_alpha=False,
            exif_orientation=None,
            file_size_bytes=None,
            has_jpeg_quantization=False,
            jpeg_qtable_mean=None,
        )

    size_bytes = p.stat().st_size
    try:
        with Image.open(p) as img:
            img.load()
            fmt = img.format
            orig_mode = img.mode
            has_alpha = orig_mode in ("RGBA", "LA") or (orig_mode == "P" and "transparency" in img.info)
            exif = img.getexif()
            exif_orient = int(exif.get(274)) if exif and 274 in exif else None
            qtables = getattr(img, "quantization", None)
            has_q = bool(qtables)
            q_mean: float | None = None
            if qtables:
                vals = [float(v) for tbl in qtables.values() for v in tbl]
                if vals:
                    q_mean = round(float(np.mean(vals)), 3)

            transposed = ImageOps.exif_transpose(img)
            w, h = transposed.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid dimensions {w}x{h}")

            return ImageValidationStats(
                exists=True,
                decodable=True,
                error=None,
                width=int(w),
                height=int(h),
                aspect_ratio=round(float(w / h), 4),
                image_format=fmt,
                original_mode=orig_mode,
                has_alpha=has_alpha,
                exif_orientation=exif_orient,
                file_size_bytes=int(size_bytes),
                has_jpeg_quantization=has_q,
                jpeg_qtable_mean=q_mean,
            )
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return ImageValidationStats(
            exists=True,
            decodable=False,
            error=f"{type(exc).__name__}: {exc}",
            width=None,
            height=None,
            aspect_ratio=None,
            image_format=None,
            original_mode=None,
            has_alpha=False,
            exif_orientation=None,
            file_size_bytes=int(size_bytes),
            has_jpeg_quantization=False,
            jpeg_qtable_mean=None,
        )


def compute_clip_center_crop_box(width: int, height: int, size: int = CLIP_IMAGE_SIZE) -> tuple[float, float, float, float]:
    """Compute the normalized [x1, y1, x2, y2] region retained by CLIP Resize(224) + CenterCrop(224)."""
    if width <= 0 or height <= 0:
        return (0.0, 0.0, 1.0, 1.0)
    if width < height:
        new_w = float(size)
        new_h = float(size * height / width)
    else:
        new_h = float(size)
        new_w = float(size * width / height)

    left = (new_w - size) / 2.0
    top = (new_h - size) / 2.0
    right = left + size
    bottom = top + size
    return (left / new_w, top / new_h, right / new_w, bottom / new_h)


def bbox_center_crop_retention(
    bbox_xyxy: list[float] | tuple[float, float, float, float],
    width: int,
    height: int,
    size: int = CLIP_IMAGE_SIZE,
) -> float:
    """Return fraction of ``fake_image_box`` area preserved after CLIP Resize+CenterCrop."""
    if not bbox_xyxy or len(bbox_xyxy) != 4 or width <= 0 or height <= 0:
        return 1.0
    bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
    bx1_n, by1_n, bx2_n, by2_n = bx1 / width, by1 / height, bx2 / width, by2 / height
    box_area = max(0.0, bx2_n - bx1_n) * max(0.0, by2_n - by1_n)
    if box_area <= 0.0:
        return 1.0

    cx1, cy1, cx2, cy2 = compute_clip_center_crop_box(width, height, size=size)
    ix1, iy1 = max(bx1_n, cx1), max(by1_n, cy1)
    ix2, iy2 = min(bx2_n, cx2), min(by2_n, cy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return round(float(inter / box_area), 4)


def normalize_caption(text: Any) -> str:
    """Minimal semantic-preserving text normalization for CLIP and TF-IDF inputs.

    Preserves case, negations, named entities, numbers, dates, and meaningful
    punctuation while repairing HTML entities, invalid Unicode, and whitespace.
    """
    if text is None:
        return ""
    s = str(text)
    s = unicodedata.normalize("NFKC", s)
    s = html.unescape(s)
    s = _HTML_TAG_RE.sub(" ", s)
    # Remove replacement / control characters while keeping normal punctuation
    s = "".join(ch if (ch == "\n" or unicodedata.category(ch)[0] != "C") else " " for ch in s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def resize_and_pad_square(
    image: Image.Image,
    size: int = CLIP_IMAGE_SIZE,
    fill_rgb: tuple[int, int, int] = CLIP_PAD_RGB,
) -> Image.Image:
    """Aspect-ratio-preserving bicubic resize (max side = size) with deterministic symmetric padding."""
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")
    scale = size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill_rgb)
    offset_x = (size - new_w) // 2
    offset_y = (size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def build_multimodal_image_transform(variant: str = "clip_crop") -> transforms.Compose:
    """Return deterministic image transform for multimodal CLIP encoders.

    Variants:
    - ``clip_crop``: Official CLIP Resize(224, BICUBIC) + CenterCrop(224) + Normalize.
    - ``pad_square``: Aspect-preserving resize + deterministic neutral padding to 224x224 + Normalize.
    """
    if variant not in SUPPORTED_MULTIMODAL_VARIANTS:
        raise ValueError(f"Unknown multimodal variant {variant!r}; expected {SUPPORTED_MULTIMODAL_VARIANTS}.")

    if variant == "clip_crop":
        spatial = [
            transforms.Resize(CLIP_IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(CLIP_IMAGE_SIZE),
        ]
    else:
        spatial = [transforms.Lambda(lambda im: resize_and_pad_square(im, size=CLIP_IMAGE_SIZE))]

    return transforms.Compose(
        [
            *spatial,
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )


def build_ufd_image_transform() -> transforms.Compose:
    """Return official UniversalFakeDetect transform (CenterCrop(224) without Resize)."""
    return transforms.Compose(
        [
            transforms.CenterCrop(CLIP_IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )
