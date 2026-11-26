"""Unified dataset manifest schema and label mapping utilities.

Implements strict task separation across:
1. Overall dataset manipulation (DGM4 ``orig`` vs any manipulation)
2. Visual manipulation (DGM4 ``face_swap`` / ``face_attribute``)
3. Textual manipulation (DGM4 ``text_swap`` / ``text_attribute``)
4. Synthetic image origin (GenImage / UniversalFakeDetect domain)
5. Image-text consistency (explicit matched vs mismatched annotations)
6. Factual credibility (kept ``"unknown"`` when unverified)

Unavailable labels are always represented explicitly as ``UNKNOWN = "unknown"``
and never silently converted to negative (``0``) labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

UNKNOWN = "unknown"

VALID_BINARY_VALUES = {0, 1, UNKNOWN}
VALID_SPLITS = {"train", "val", "test", "unassigned"}

# Verified against hsrr/DGM4 tools/multilabel_metrics.py
DGM4_CATEGORY_BITS: dict[str, tuple[int, int, int, int]] = {
    "orig": (0, 0, 0, 0),
    "face_swap": (1, 0, 0, 0),
    "face_attribute": (0, 1, 0, 0),
    "text_swap": (0, 0, 1, 0),
    "text_attribute": (0, 0, 0, 1),
    "face_swap&text_swap": (1, 0, 1, 0),
    "face_swap&text_attribute": (1, 0, 0, 1),
    "face_attribute&text_swap": (0, 1, 1, 0),
    "face_attribute&text_attribute": (0, 1, 0, 1),
}

SUPPORTED_DGM4_CATEGORIES = tuple(DGM4_CATEGORY_BITS.keys())


@dataclass
class UnifiedManifestRecord:
    """Machine-readable unified dataset manifest record."""

    sample_id: str
    dataset_source: str
    dataset_version: str
    image_path: str
    caption: str | None
    original_image_id: str
    original_caption_id: str
    content_group_id: str
    image_origin_label: int | str
    visual_manipulation_label: int | str
    textual_manipulation_label: int | str
    overall_manipulation_label: int | str
    image_text_consistency_label: int | str
    manipulation_category: str
    generator_name: str
    annotation_availability: dict[str, bool] = field(default_factory=dict)
    image_sha256: str = UNKNOWN
    perceptual_hash: str = UNKNOWN
    split: str = "unassigned"

    def __post_init__(self) -> None:
        for field_name in (
            "image_origin_label",
            "visual_manipulation_label",
            "textual_manipulation_label",
            "overall_manipulation_label",
            "image_text_consistency_label",
        ):
            val = getattr(self, field_name)
            if val not in VALID_BINARY_VALUES:
                raise ValueError(
                    f"Invalid value {val!r} for {field_name}; expected 0, 1, or {UNKNOWN!r}."
                )
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {self.split!r}; expected one of {VALID_SPLITS}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON/CSV-friendly dictionary."""
        return asdict(self)


def parse_dgm4_labels(fake_cls: str) -> dict[str, int | str]:
    """Map an official DGM4 ``fake_cls`` string to separated task labels.

    Returns a dictionary containing:
    - ``face_swap``, ``face_attribute``, ``text_swap``, ``text_attribute`` (0/1)
    - ``visual_manipulation_label`` (1 if FS or FA else 0)
    - ``textual_manipulation_label`` (1 if TS or TA else 0)
    - ``overall_manipulation_label`` (0 if ``orig`` else 1)
    - ``image_origin_label`` (0 for real unedited VisualNews photos; ``"unknown"``
      for face-manipulated images since localized face edits are not full-image
      generative synthesis)
    - ``image_text_consistency_label`` (``"unknown"`` because DGM4 does not
      provide explicit semantic consistency ground truth)
    """
    if fake_cls not in DGM4_CATEGORY_BITS:
        raise ValueError(
            f"Unsupported DGM4 fake_cls {fake_cls!r}. Expected one of {SUPPORTED_DGM4_CATEGORIES}."
        )

    fs, fa, ts, ta = DGM4_CATEGORY_BITS[fake_cls]
    visual = 1 if (fs or fa) else 0
    textual = 1 if (ts or ta) else 0
    overall = 0 if fake_cls == "orig" else 1
    # Unedited images in DGM4 (orig, text_swap, text_attribute) are authentic VisualNews photos (0).
    # Face-edited images are locally forged, not full-image AI generation, so image_origin_label is UNKNOWN.
    image_origin: int | str = 0 if visual == 0 else UNKNOWN

    return {
        "face_swap": fs,
        "face_attribute": fa,
        "text_swap": ts,
        "text_attribute": ta,
        "visual_manipulation_label": visual,
        "textual_manipulation_label": textual,
        "overall_manipulation_label": overall,
        "image_origin_label": image_origin,
        "image_text_consistency_label": UNKNOWN,
    }


def extract_dgm4_generator(image_rel_path: str, fake_cls: str) -> str:
    """Infer DGM4 manipulation generator or origin news source from path."""
    lower = image_rel_path.lower()
    if fake_cls == "orig" or "/origin/" in lower:
        for outlet in ("bbc", "guardian", "usa_today", "washington_post"):
            if f"/{outlet}/" in lower:
                return f"real:{outlet}"
        return "real:visualnews"
    for gen in ("simswap", "infoswap", "hfgi", "styleclip"):
        if gen in lower:
            return gen
    if fake_cls in ("text_swap", "text_attribute"):
        return "text_only_edit"
    return UNKNOWN


def build_dgm4_manifest_record(
    raw_item: dict[str, Any],
    split: str = "unassigned",
    dataset_version: str = "huggingface-rshaojimmy-DGM4",
) -> UnifiedManifestRecord:
    """Construct a validated ``UnifiedManifestRecord`` from a raw DGM4 JSON item."""
    raw_id = str(raw_item["id"])
    image_path = str(raw_item["image"])
    caption = str(raw_item.get("text", ""))
    fake_cls = str(raw_item["fake_cls"])
    labels = parse_dgm4_labels(fake_cls)

    availability = {
        "overall_manipulation": True,
        "visual_manipulation": True,
        "textual_manipulation": True,
        "image_origin": labels["image_origin_label"] != UNKNOWN,
        "image_text_consistency": False,
        "factual_credibility": False,
    }

    return UnifiedManifestRecord(
        sample_id=f"dgm4_{split}_{raw_id}_{fake_cls}",
        dataset_source="DGM4",
        dataset_version=dataset_version,
        image_path=image_path,
        caption=caption,
        original_image_id=raw_id,
        original_caption_id=raw_id,
        content_group_id=f"visualnews_{raw_id}",
        image_origin_label=labels["image_origin_label"],
        visual_manipulation_label=labels["visual_manipulation_label"],
        textual_manipulation_label=labels["textual_manipulation_label"],
        overall_manipulation_label=labels["overall_manipulation_label"],
        image_text_consistency_label=labels["image_text_consistency_label"],
        manipulation_category=fake_cls,
        generator_name=extract_dgm4_generator(image_path, fake_cls),
        annotation_availability=availability,
        split=split,
    )


def masked_label_mask(labels: list[int | str]) -> list[bool]:
    """Return boolean supervision mask where True indicates a known (0/1) label."""
    return [val in (0, 1) for val in labels]
