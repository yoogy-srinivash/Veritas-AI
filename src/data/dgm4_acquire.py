"""DGM4 dataset metadata inspection, resumable archive acquisition, and selective extraction."""

from __future__ import annotations

import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from src.data.schema import SUPPORTED_DGM4_CATEGORIES

DGM4_REPO_ID = "rshaojimmy/DGM4"
METADATA_FILES = ("metadata/train.json", "metadata/val.json", "metadata/test.json")


def inspect_dgm4_remote_repo() -> dict[str, Any]:
    """Query Hugging Face Hub API for pinned commit SHA and file sizes without downloading archives."""
    api = HfApi()
    info = api.dataset_info(DGM4_REPO_ID, files_metadata=True)
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for s in info.siblings:
        sz = int(s.size or 0)
        total_bytes += sz
        files.append({"rfilename": s.rfilename, "size_bytes": sz, "size_mb": round(sz / 1e6, 2)})
    return {
        "repo_id": DGM4_REPO_ID,
        "pinned_revision": info.sha,
        "license": "apache-2.0",
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 3),
        "files": files,
    }


def download_dgm4_metadata(raw_dir: Path, revision: str) -> dict[str, Path]:
    """Download train.json, val.json, and test.json to D: drive raw_dir using pinned revision."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for rel in METADATA_FILES:
        local = hf_hub_download(
            repo_id=DGM4_REPO_ID,
            repo_type="dataset",
            filename=rel,
            revision=revision,
            local_dir=str(raw_dir),
        )
        split_name = Path(rel).stem
        paths[split_name] = Path(local)
    return paths


def _archive_for_image_path(rel_path: str) -> str:
    # Example: "DGM4/origin/usa_today/0048/120.jpg" -> "origin/usa_today.zip"
    # Example: "DGM4/manipulation/simswap/683133-013337-simswap.jpg" -> "manipulation/simswap.zip"
    # Note: HF zip for HFGI is "manipulation/HFGI.zip", infoswap is "manipulation/infoswap.zip"
    parts = rel_path.replace("\\", "/").split("/")
    if len(parts) >= 3 and parts[0] == "DGM4":
        group, sub = parts[1], parts[2]
        return f"{group}/{sub}.zip"
    return "unknown"


def audit_dgm4_metadata(metadata_paths: dict[str, Path]) -> dict[str, Any]:
    """Audit counts, schema, IDs, categories, archive mapping, and contradictory annotations."""
    summary: dict[str, Any] = {"splits": {}, "overall_totals": {}}
    global_cat = Counter()
    global_arch = Counter()
    all_split_orig_ids: dict[str, set[str]] = {}
    anomalies: list[dict[str, Any]] = []

    for split_name, path in metadata_paths.items():
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)

        cat_counts = Counter()
        arch_counts = Counter()
        orig_ids: set[str] = set()
        missing_text = 0
        missing_image = 0
        unexpected_cls = Counter()
        contradictory_ann = 0

        for item in items:
            raw_id = str(item.get("id", ""))
            if raw_id:
                orig_ids.add(raw_id)
            img = item.get("image")
            txt = item.get("text")
            fcls = item.get("fake_cls")
            fbox = item.get("fake_image_box") or []
            ftext = item.get("fake_text_pos") or []

            if not img:
                missing_image += 1
            if txt is None or not str(txt).strip():
                missing_text += 1
            if fcls not in SUPPORTED_DGM4_CATEGORIES:
                unexpected_cls[str(fcls)] += 1
            else:
                cat_counts[fcls] += 1
                global_cat[fcls] += 1

            arch = _archive_for_image_path(str(img or ""))
            arch_counts[arch] += 1
            global_arch[arch] += 1

            has_vis_cls = isinstance(fcls, str) and ("face_swap" in fcls or "face_attribute" in fcls)
            has_txt_cls = isinstance(fcls, str) and ("text_swap" in fcls or "text_attribute" in fcls)
            if (has_vis_cls and len(fbox) != 4) or ((not has_vis_cls) and len(fbox) > 0):
                contradictory_ann += 1
                if len(anomalies) < 25:
                    anomalies.append({"split": split_name, "id": raw_id, "fake_cls": fcls, "issue": "bbox_mismatch", "fake_image_box": fbox})
            if (has_txt_cls and len(ftext) == 0) or ((not has_txt_cls) and len(ftext) > 0):
                contradictory_ann += 1
                if len(anomalies) < 25:
                    anomalies.append({"split": split_name, "id": raw_id, "fake_cls": fcls, "issue": "text_pos_mismatch", "fake_text_pos_len": len(ftext)})

        all_split_orig_ids[split_name] = orig_ids
        summary["splits"][split_name] = {
            "num_samples": len(items),
            "unique_original_ids": len(orig_ids),
            "missing_image": missing_image,
            "missing_text": missing_text,
            "unexpected_fake_cls": dict(unexpected_cls),
            "contradictory_bbox_or_text_pos": contradictory_ann,
            "categories": dict(cat_counts),
            "archives": dict(arch_counts),
        }

    # Check official cross-split original_id overlap in raw DGM4
    split_names = list(all_split_orig_ids.keys())
    official_id_overlaps: dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            official_id_overlaps[f"{a}_vs_{b}"] = len(all_split_orig_ids[a] & all_split_orig_ids[b])

    summary["overall_totals"] = {
        "total_samples": sum(v["num_samples"] for v in summary["splits"].values()),
        "categories": dict(global_cat),
        "archives": dict(global_arch),
        "official_id_overlaps": official_id_overlaps,
        "sample_anomalies": anomalies,
    }
    return summary


def check_disk_budget(target_dir: Path, required_bytes: int, min_free_after_gb: float = 10.0) -> dict[str, Any]:
    """Verify target drive retains at least ``min_free_after_gb`` after planned acquisition."""
    usage = shutil.disk_usage(target_dir)
    free_gb = usage.free / 1e9
    req_gb = required_bytes / 1e9
    projected_free_gb = (usage.free - required_bytes) / 1e9
    ok = projected_free_gb >= min_free_after_gb
    return {
        "drive_path": str(target_dir),
        "current_free_gb": round(free_gb, 2),
        "required_gb": round(req_gb, 2),
        "projected_free_gb": round(projected_free_gb, 2),
        "min_free_after_gb": min_free_after_gb,
        "within_budget": ok,
    }


def download_dgm4_archives(
    raw_dir: Path,
    revision: str,
    archive_rel_paths: list[str],
) -> dict[str, Path]:
    """Resumably download required DGM4 image zip archives to D: via HF Hub."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}
    for rel in archive_rel_paths:
        local = hf_hub_download(
            repo_id=DGM4_REPO_ID,
            repo_type="dataset",
            filename=rel,
            revision=revision,
            local_dir=str(raw_dir),
        )
        downloaded[rel] = Path(local)
    return downloaded


def extract_selected_images_from_archives(
    archive_map: dict[str, Path],
    required_rel_paths: list[str],
    output_root: Path,
) -> dict[str, Any]:
    """Safely extract ONLY the selected image paths from DGM4 zip archives without full unpacking."""
    output_root.mkdir(parents=True, exist_ok=True)
    by_archive: dict[str, list[str]] = defaultdict(list)
    for rel in required_rel_paths:
        by_archive[_archive_for_image_path(rel)].append(rel)

    extracted = 0
    skipped_existing = 0
    missing_in_zip: list[str] = []

    for arch_rel, rel_paths in by_archive.items():
        zip_path = archive_map.get(arch_rel)
        if zip_path is None or not zip_path.exists():
            missing_in_zip.extend(rel_paths)
            continue

        with zipfile.ZipFile(zip_path, "r") as zf:
            # Build lookup handling possible leading "DGM4/" or archive-relative prefixes
            members = {m.replace("\\", "/"): m for m in zf.namelist() if not m.endswith("/")}
            # Also suffix lookup by relative path after "DGM4/" or last 2-3 segments
            by_suffix: dict[str, str] = {}
            for norm_m, orig_m in members.items():
                by_suffix[norm_m] = orig_m
                parts = norm_m.split("/")
                if len(parts) >= 2:
                    by_suffix["/".join(parts[-2:])] = orig_m
                if len(parts) >= 3:
                    by_suffix["/".join(parts[-3:])] = orig_m

            for rel in rel_paths:
                norm_rel = rel.replace("\\", "/")
                dest = output_root / norm_rel
                if dest.exists() and dest.stat().st_size > 0:
                    skipped_existing += 1
                    continue

                # Prevent path traversal
                resolved_dest = dest.resolve()
                if not str(resolved_dest).startswith(str(output_root.resolve())):
                    raise ValueError(f"Unsafe zip extraction path: {norm_rel}")

                stripped = norm_rel[len("DGM4/") :] if norm_rel.startswith("DGM4/") else norm_rel
                candidate_keys = [
                    norm_rel,
                    stripped,
                    "/".join(norm_rel.split("/")[-3:]),
                    "/".join(norm_rel.split("/")[-2:]),
                ]
                member_name = next((by_suffix[k] for k in candidate_keys if k in by_suffix), None)
                if member_name is None:
                    missing_in_zip.append(norm_rel)
                    continue

                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member_name, "r") as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted += 1

    return {
        "requested": len(required_rel_paths),
        "extracted_new": extracted,
        "skipped_existing": skipped_existing,
        "missing_in_zip": missing_in_zip,
    }
