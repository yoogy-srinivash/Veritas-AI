"""Representative sample visualization report generator for manual review."""

from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.data.preprocess import compute_clip_center_crop_box, load_rgb_image
from src.data.schema import SUPPORTED_DGM4_CATEGORIES


def _encode_annotated_thumbnail(
    image_path: Path,
    fake_image_box: list[float] | None,
    max_side: int = 320,
) -> str:
    img = load_rgb_image(image_path)
    w, h = img.size
    draw = ImageDraw.Draw(img)

    # Draw CLIP CenterCrop(224) region in blue dashed-like rectangle
    cx1, cy1, cx2, cy2 = compute_clip_center_crop_box(w, h)
    draw.rectangle([cx1 * w, cy1 * h, cx2 * w, cy2 * h], outline=(30, 120, 255), width=2)

    # Draw manipulated face bounding box in red if present
    if fake_image_box and len(fake_image_box) == 4:
        bx1, by1, bx2, by2 = [float(v) for v in fake_image_box]
        draw.rectangle([bx1, by1, bx2, by2], outline=(230, 30, 30), width=3)

    img.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _highlight_caption(caption: str, fake_text_pos: list[int] | None) -> str:
    words = caption.split(" ")
    pos_set = set(fake_text_pos or [])
    out = []
    for idx, tok in enumerate(words):
        esc = html.escape(tok)
        if idx in pos_set:
            out.append(f'<mark style="background:#ffe082;padding:0 2px;border-radius:2px;">{esc}</mark>')
        else:
            out.append(esc)
    return " ".join(out)


def generate_sample_visualization_html(
    samples: list[dict[str, Any]],
    image_root: Path,
    output_html: Path,
    per_category: int = 5,
) -> dict[str, Any]:
    """Create a self-contained HTML inspection report with >=5 samples per DGM4 category."""
    grouped: dict[str, list[dict[str, Any]]] = {c: [] for c in SUPPORTED_DGM4_CATEGORIES}
    # Prefer val/train diversity
    for s in samples:
        cat = s["manipulation_category"]
        if cat in grouped and len(grouped[cat]) < per_category:
            grouped[cat].append(s)

    flagged: list[str] = []
    cards_html: list[str] = []

    for cat in SUPPORTED_DGM4_CATEGORIES:
        cat_items = grouped[cat]
        cards_html.append(f"<h2>Category: <code>{html.escape(cat)}</code> ({len(cat_items)} samples)</h2>")
        cards_html.append('<div class="grid">')
        for s in cat_items:
            img_path = image_root / s["image_path"]
            fbox = s.get("fake_image_box") or []
            ftext = s.get("fake_text_pos") or []
            anomalies = []
            if s["visual_manipulation_label"] == 1 and len(fbox) != 4:
                anomalies.append("missing_fake_image_box")
            if s["textual_manipulation_label"] == 1 and len(ftext) == 0:
                anomalies.append("missing_fake_text_pos")
            if s.get("bbox_crop_retention", 1.0) < 0.5:
                anomalies.append(f"low_clip_crop_retention={s.get('bbox_crop_retention')}")
            if s.get("clip_token_len", 0) > 77:
                anomalies.append(f"clip_truncated_tokens={s.get('clip_token_len')}")
            if anomalies:
                flagged.append(f"{s['sample_id']}: {', '.join(anomalies)}")

            b64 = _encode_annotated_thumbnail(img_path, fbox)
            cap_html = _highlight_caption(s.get("caption", ""), ftext)
            flag_html = (
                f'<div class="flag">Flags: {html.escape(", ".join(anomalies))}</div>'
                if anomalies
                else '<div class="ok">Flags: none</div>'
            )
            cards_html.append(
                f"""
                <div class="card">
                  <img src="data:image/jpeg;base64,{b64}" alt="{html.escape(s['sample_id'])}" />
                  <div class="meta">
                    <div><b>Sample ID:</b> <code>{html.escape(s['sample_id'])}</code> | <b>Split:</b> {html.escape(s['split'])}</div>
                    <div><b>Group:</b> <code>{html.escape(s['content_group_id'])}</code> | <b>Gen:</b> {html.escape(s['generator_name'])}</div>
                    <div><b>Labels:</b> overall={s['overall_manipulation_label']}, visual={s['visual_manipulation_label']}, textual={s['textual_manipulation_label']}, origin={s['image_origin_label']}, consistency={s['image_text_consistency_label']}</div>
                    <div><b>Box:</b> {html.escape(str(fbox))} | <b>Crop retention:</b> {s.get('bbox_crop_retention', 1.0)} | <b>Tokens:</b> {s.get('clip_token_len', '?')}/77</div>
                    <p class="cap">{cap_html}</p>
                    {flag_html}
                  </div>
                </div>
                """
            )
        cards_html.append("</div>")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>DGM4 Representative Sample Inspection (Phase A1)</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; background: #fafafa; color: #1a1a1a; }}
    .legend {{ background: #fff; border: 1px solid #ddd; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; margin-bottom: 28px; }}
    .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }}
    .card img {{ width: 100%; max-height: 260px; object-fit: contain; background: #111; }}
    .meta {{ padding: 10px 12px; font-size: 12.5px; line-height: 1.45; }}
    .cap {{ margin: 8px 0; font-size: 13px; background: #f5f7fa; padding: 6px 8px; border-radius: 4px; }}
    .flag {{ color: #b71c1c; font-weight: 600; }}
    .ok {{ color: #2e7d32; }}
  </style>
</head>
<body>
  <h1>DGM4 Representative Sample Inspection (Phase A1 — Pending Manual Review)</h1>
  <div class="legend">
    <b>Visual Overlay Legend:</b>
    <span style="color:#e61e1e;font-weight:bold;">Red box</span> = DGM4 <code>fake_image_box</code> |
    <span style="color:#1e78ff;font-weight:bold;">Blue box</span> = CLIP <code>CenterCrop(224)</code> retained region |
    <mark style="background:#ffe082;">Yellow highlight</mark> = DGM4 <code>fake_text_pos</code> tokens.<br/>
    <b>Note:</b> Automated checks only; manual human review has not yet been recorded.
  </div>
  {''.join(cards_html)}
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(page)

    return {
        "categories_rendered": len(SUPPORTED_DGM4_CATEGORIES),
        "samples_per_category": {c: len(grouped[c]) for c in SUPPORTED_DGM4_CATEGORIES},
        "total_rendered": sum(len(v) for v in grouped.values()),
        "flagged_samples": flagged,
    }
