"""Stage B — VERITE Dataset Audit & Evaluation Status Report.

Inspects data/raw/verite_meta/VERITE.zip, documents VERITE's label taxonomy
and semantic differences from DGM4, and checks whether image files are present
to run inference.

Outputs: reports/stage_b_verite_report.json
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERITE_ZIP = ROOT / "data" / "raw" / "verite_meta" / "VERITE.zip"
OUT_REPORT = ROOT / "reports" / "stage_b_verite_report.json"


def main():
    report: dict = {
        "dataset": "VERITE (Zenodo record 10474450, CC-BY-4.0)",
        "zip_path": str(VERITE_ZIP),
        "zip_exists": VERITE_ZIP.exists(),
    }

    if not VERITE_ZIP.exists():
        report["status"] = "NOT_RUN"
        report["reason"] = "VERITE.zip not found locally."
        OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"VERITE report saved (missing zip): {OUT_REPORT}")
        return

    with zipfile.ZipFile(VERITE_ZIP) as zf:
        names = zf.namelist()
        image_files = [n for n in names if n.startswith("VERITE/images/") and not n.endswith("/")]
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open("VERITE/VERITE.csv"), encoding="utf-8")))

    label_counts = dict(Counter(r["label"] for r in rows))

    report.update({
        "n_rows": len(rows),
        "label_distribution": label_counts,
        "n_image_files_in_zip": len(image_files),
        "label_semantics": {
            "true": "Authentic image with accurate caption.",
            "miscaptioned": "Authentic image paired with a false or misleading caption (semantic/factual distortion, not necessarily pixel manipulation).",
            "out-of-context": "Authentic image repurposed from an unrelated event/context (similar to NewsCLIPpings mismatch, distinct from DGM4 face/text manipulation).",
        },
        "semantic_difference_from_dgm4": (
            "DGM4 focuses on localized multimodal manipulation (face_swap, face_attribute, "
            "text_swap, text_attribute). VERITE evaluates real-world out-of-context and "
            "miscaptioned news pairs without synthetic face edits, so DGM4-trained HAMMER "
            "scores cannot be directly equated to VERITE miscaptioned/out-of-context labels."
        ),
        "status": "NOT_RUN" if len(image_files) == 0 else "READY",
        "reason": (
            "VERITE.zip contains only metadata CSVs (VERITE.csv, VERITE_articles.csv); "
            "VERITE/images/ directory is empty (0 image files). Image binaries are not "
            "distributed inside the local archive."
            if len(image_files) == 0
            else "Images available."
        ),
    })

    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"VERITE report saved: {OUT_REPORT} (status={report['status']})")


if __name__ == "__main__":
    main()
