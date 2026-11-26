"""Build the 20-example demo dataset and manifest from existing dev/cal splits.

Selects 20 real examples:
  - 4 Genuine (3 DGM4 dev orig + 1 NewsCLIPpings val consistent)
  - 4 Visual manipulation (2 DGM4 dev face_swap + 2 face_attribute)
  - 3 Textual manipulation (2 DGM4 dev text_swap + 1 text_attribute)
  - 2 Combined manipulation (1 face_swap&text_swap + 1 face_attribute&text_swap)
  - 3 AI-generated (GenImage cal/val: honest disclosure + deceptive framing)
  - 2 Mismatch (NewsCLIPpings val mismatched pairs)
  - 2 Challenging (1 JPEG QF=70 compressed pristine image + 1 borderline/ambiguous pristine)

Originals are copied unmodified to data/demo_examples/originals/ (for real inference).
Optimized thumbnails are saved separately to data/demo_examples/thumbnails/.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = ROOT / "data" / "demo_examples"
ORIG_DIR = DEMO_DIR / "originals"
THUMB_DIR = DEMO_DIR / "thumbnails"
MANIFEST_PATH = DEMO_DIR / "manifest.json"

DGM4_DEV = ROOT / "data" / "manifests" / "dgm4_hammer_dev_v1.csv"
DGM4_IMG = ROOT / "data" / "processed" / "dgm4_subset"
NC_VAL = ROOT / "data" / "manifests" / "newsclippings_val_v1.csv"
NC_IMG = ROOT / "data" / "processed" / "newsclippings_subset"
GI_VAL = ROOT / "data" / "manifests" / "genimage_a6_val_unseen_v2.csv"
GI_VAL_SEEN = ROOT / "data" / "manifests" / "genimage_a6_val_seen_v2.csv"
GI_IMG = ROOT / "data" / "processed" / "genimage_a6_v2"


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_dgm4(rows: list[dict], category: str, count: int, offset: int = 0) -> list[dict]:
    matches = [
        r for r in rows
        if r["manipulation_category"] == category and (DGM4_IMG / r["image_path"]).exists()
    ]
    return matches[offset : offset + count]


def save_thumb(src: Path, dst: Path, max_side: int = 320) -> None:
    with Image.open(src) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=82, optimize=True)


def add_example(
    examples: list[dict],
    ex_id: str,
    title: str,
    category: str,
    src_img: Path,
    caption: str,
    source_dataset: str,
    ground_truth: dict,
    attribution: str,
    compress_qf: int | None = None,
) -> None:
    ext = ".jpg" if compress_qf is not None else (src_img.suffix.lower() or ".jpg")
    orig_name = f"{ex_id}{ext}"
    thumb_name = f"{ex_id}_thumb.jpg"
    orig_dst = ORIG_DIR / orig_name
    thumb_dst = THUMB_DIR / thumb_name

    if compress_qf is not None:
        with Image.open(src_img) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=compress_qf)
            orig_dst.write_bytes(buf.getvalue())
    else:
        shutil.copy2(src_img, orig_dst)

    save_thumb(orig_dst, thumb_dst)

    examples.append({
        "id": ex_id,
        "title": title,
        "category": category,
        "original_filename": orig_name,
        "thumbnail_filename": thumb_name,
        "caption": caption,
        "source_dataset": source_dataset,
        "ground_truth": ground_truth,
        "attribution": attribution,
    })


def main() -> None:
    ORIG_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)

    dgm4_rows = load_rows(DGM4_DEV)
    nc_rows = load_rows(NC_VAL)
    gi_unseen_rows = load_rows(GI_VAL)
    gi_seen_rows = load_rows(GI_VAL_SEEN)

    examples: list[dict] = []

    # 1. 4 Genuine examples (3 DGM4 dev orig + 1 NC val consistent)
    origs = pick_dgm4(dgm4_rows, "orig", 6)
    for i, r in enumerate(origs[:3], start=1):
        add_example(
            examples,
            ex_id=f"ex_0{i}_genuine_dgm4",
            title=f"Authentic News Photo #{i}",
            category="Genuine",
            src_img=DGM4_IMG / r["image_path"],
            caption=r["caption"],
            source_dataset=f"DGM4 dev ({r['sample_id']})",
            ground_truth={
                "overall_manipulation": "Authentic (orig)",
                "manipulation_category": r["manipulation_category"],
                "synthetic_origin": "Real camera photograph",
            },
            attribution="DGM4 / VisualNews (non-commercial research dataset; kept local).",
        )

    nc_match = next(
        r for r in nc_rows
        if int(r["image_text_consistency_label"]) == 0 and (NC_IMG / r["image_path"]).exists()
    )
    add_example(
        examples,
        ex_id="ex_04_genuine_nc",
        title="Consistent News Caption Pair",
        category="Genuine",
        src_img=NC_IMG / nc_match["image_path"],
        caption=nc_match["caption"],
        source_dataset=f"NewsCLIPpings val ({nc_match['sample_id']})",
        ground_truth={
            "overall_manipulation": "Authentic / Consistent",
            "consistency_label": "Match (0)",
            "synthetic_origin": "Real camera photograph",
        },
        attribution="NewsCLIPpings / VisualNews (non-commercial research dataset; kept local).",
    )

    # 2. 4 Visual manipulation examples (2 face_swap + 2 face_attribute)
    for i, r in enumerate(pick_dgm4(dgm4_rows, "face_swap", 2), start=1):
        add_example(
            examples,
            ex_id=f"ex_0{4+i}_vis_faceswap",
            title=f"Face Swap Edit #{i}",
            category="Manipulated",
            src_img=DGM4_IMG / r["image_path"],
            caption=r["caption"],
            source_dataset=f"DGM4 dev ({r['sample_id']})",
            ground_truth={
                "overall_manipulation": "Manipulated (1)",
                "manipulation_category": r["manipulation_category"],
                "modality": "Visual manipulation",
            },
            attribution="DGM4 (non-commercial research dataset; kept local).",
        )

    for i, r in enumerate(pick_dgm4(dgm4_rows, "face_attribute", 2), start=1):
        add_example(
            examples,
            ex_id=f"ex_0{6+i}_vis_faceattr",
            title=f"Facial Attribute Edit #{i}",
            category="Manipulated",
            src_img=DGM4_IMG / r["image_path"],
            caption=r["caption"],
            source_dataset=f"DGM4 dev ({r['sample_id']})",
            ground_truth={
                "overall_manipulation": "Manipulated (1)",
                "manipulation_category": r["manipulation_category"],
                "modality": "Visual manipulation",
            },
            attribution="DGM4 (non-commercial research dataset; kept local).",
        )

    # 3. 3 Textual manipulation examples (2 text_swap + 1 text_attribute)
    for i, r in enumerate(pick_dgm4(dgm4_rows, "text_swap", 2), start=1):
        add_example(
            examples,
            ex_id=f"ex_0{8+i}_txt_swap",
            title=f"Altered Caption Entity #{i}",
            category="Manipulated",
            src_img=DGM4_IMG / r["image_path"],
            caption=r["caption"],
            source_dataset=f"DGM4 dev ({r['sample_id']})",
            ground_truth={
                "overall_manipulation": "Manipulated (1)",
                "manipulation_category": r["manipulation_category"],
                "modality": "Textual manipulation",
            },
            attribution="DGM4 (non-commercial research dataset; kept local).",
        )

    ta_row = pick_dgm4(dgm4_rows, "text_attribute", 1)[0]
    add_example(
        examples,
        ex_id="ex_11_txt_attr",
        title="Caption Sentiment Edit",
        category="Manipulated",
        src_img=DGM4_IMG / ta_row["image_path"],
        caption=ta_row["caption"],
        source_dataset=f"DGM4 dev ({ta_row['sample_id']})",
        ground_truth={
            "overall_manipulation": "Manipulated (1)",
            "manipulation_category": ta_row["manipulation_category"],
            "modality": "Textual manipulation",
        },
        attribution="DGM4 (non-commercial research dataset; kept local).",
    )

    # 4. 2 Combined image-text manipulation examples
    comb1 = pick_dgm4(dgm4_rows, "face_swap&text_swap", 1)[0]
    add_example(
        examples,
        ex_id="ex_12_comb_fs_ts",
        title="Combined Face + Text Swap",
        category="Manipulated",
        src_img=DGM4_IMG / comb1["image_path"],
        caption=comb1["caption"],
        source_dataset=f"DGM4 dev ({comb1['sample_id']})",
        ground_truth={
            "overall_manipulation": "Manipulated (1)",
            "manipulation_category": comb1["manipulation_category"],
            "modality": "Combined visual + textual",
        },
        attribution="DGM4 (non-commercial research dataset; kept local).",
    )

    comb2 = pick_dgm4(dgm4_rows, "face_attribute&text_swap", 1)[0]
    add_example(
        examples,
        ex_id="ex_13_comb_fa_ts",
        title="Combined Attribute + Text Edit",
        category="Manipulated",
        src_img=DGM4_IMG / comb2["image_path"],
        caption=comb2["caption"],
        source_dataset=f"DGM4 dev ({comb2['sample_id']})",
        ground_truth={
            "overall_manipulation": "Manipulated (1)",
            "manipulation_category": comb2["manipulation_category"],
            "modality": "Combined visual + textual",
        },
        attribution="DGM4 (non-commercial research dataset; kept local).",
    )

    # 5. 3 AI-generated image examples (honest disclosure vs deceptive presentation)
    gi_syn_unseen = [
        r for r in gi_unseen_rows
        if int(r["image_origin_label"]) == 1 and (GI_IMG / r["image_path"]).exists()
    ]
    gi_syn_seen = [
        r for r in gi_seen_rows
        if int(r["image_origin_label"]) == 1 and (GI_IMG / r["image_path"]).exists()
    ]

    ai_specs = [
        (
            "ex_14_ai_honest",
            "AI Artwork (Honestly Disclosed)",
            gi_syn_unseen[0],
            "An AI-generated digital illustration created for visual demonstration.",
            "Honestly disclosed AI-generated image (synthetic origin alone is not deception)",
        ),
        (
            "ex_15_ai_deceptive",
            "AI Image as Breaking News",
            gi_syn_unseen[15] if len(gi_syn_unseen) > 15 else gi_syn_unseen[1],
            "Breaking news: eyewitness photograph captured at the scene earlier today.",
            "AI-generated image presented with a misleading breaking-news claim",
        ),
        (
            "ex_16_ai_neutral",
            "Synthetic Scene (Neutral Caption)",
            gi_syn_seen[0],
            "A digital synthetic image generated by a diffusion model.",
            "AI-generated image with neutral disclosure caption",
        ),
    ]
    for ex_id, title, r, cap, gt_note in ai_specs:
        add_example(
            examples,
            ex_id=ex_id,
            title=title,
            category="AI-generated",
            src_img=GI_IMG / r["image_path"],
            caption=cap,
            source_dataset=f"GenImage val ({r['generator_name']}, {r['sample_id']})",
            ground_truth={
                "image_origin": "AI-generated / Synthetic (1)",
                "generator": r["generator_name"],
                "context_note": gt_note,
            },
            attribution="GenImage dataset (academic research dataset; kept local).",
        )

    # 6. 2 Contextual mismatch examples (NewsCLIPpings val)
    nc_mismatches = [
        r for r in nc_rows
        if int(r["image_text_consistency_label"]) == 1 and (NC_IMG / r["image_path"]).exists()
    ]
    for i, r in enumerate(nc_mismatches[:2], start=1):
        add_example(
            examples,
            ex_id=f"ex_{16+i}_mismatch",
            title=f"Out-of-Context Caption #{i}",
            category="Mismatch",
            src_img=NC_IMG / r["image_path"],
            caption=r["caption"],
            source_dataset=f"NewsCLIPpings val ({r['sample_id']})",
            ground_truth={
                "consistency_label": "Mismatch (1) — real image paired with unrelated caption",
                "overall_manipulation": "Authentic image (no pixel/face edit)",
            },
            attribution="NewsCLIPpings / VisualNews (non-commercial research dataset; kept local).",
        )

    # 7. 2 Challenging examples (JPEG QF=70 compressed pristine + ambiguous short caption)
    chal1 = origs[3]
    add_example(
        examples,
        ex_id="ex_19_chal_jpeg70",
        title="JPEG-Compressed Authentic Photo",
        category="Challenging",
        src_img=DGM4_IMG / chal1["image_path"],
        caption=chal1["caption"],
        source_dataset=f"DGM4 dev ({chal1['sample_id']}, JPEG QF=70)",
        ground_truth={
            "overall_manipulation": "Authentic (orig) re-saved at JPEG QF=70",
            "limitation_note": "Tests known HAMMER sensitivity to JPEG recompression artifacts.",
        },
        attribution="DGM4 / VisualNews (non-commercial research dataset; kept local).",
        compress_qf=70,
    )

    chal2 = origs[4]
    add_example(
        examples,
        ex_id="ex_20_chal_ambiguous",
        title="Minimal / Ambiguous Caption",
        category="Challenging",
        src_img=DGM4_IMG / chal2["image_path"],
        caption="News photograph.",
        source_dataset=f"DGM4 dev ({chal2['sample_id']}, minimal caption)",
        ground_truth={
            "overall_manipulation": "Authentic (orig) with underspecified caption",
            "limitation_note": "Demonstrates UNCERTAIN / borderline handling on minimal context.",
        },
        attribution="DGM4 / VisualNews (non-commercial research dataset; kept local).",
    )

    assert len(examples) == 20, f"Expected 20 examples, got {len(examples)}"
    MANIFEST_PATH.write_text(json.dumps({"examples": examples}, indent=2), encoding="utf-8")
    print(f"Wrote {len(examples)} demo examples to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
