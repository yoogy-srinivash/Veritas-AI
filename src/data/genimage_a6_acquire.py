"""Phase A6.5: Separate, bias-audited GenImage acquisition for synthetic-image training,
dev validation, calibration, and locked blind evaluation (seen + unseen generators).

Strictly excludes every image filename, SHA-256, and pHash in the previously
inspected 2,396-image `genimage_eval_v1.csv` set so no data leakage occurs.
Uses `data/train/<generator>/` shards from `nebula/GenImage-arrow`.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from huggingface_hub import HfApi

from src.config import configure_local_caches, load_config
from src.data.dataset import load_frozen_manifest
from src.data.dedup import compute_file_sha256, compute_image_phash, find_near_duplicate_phash_pairs
from src.data.dgm4_acquire import check_disk_budget
from src.data.genimage_acquire import GENIMAGE_REVISION, GENIMAGE_REPO_ID, estimate_ijg_jpeg_quality
from src.data.preprocess import inspect_image_file
from src.data.schema import UNKNOWN, UnifiedManifestRecord

SEEN_GENERATORS = ("ADM", "BigGAN", "VQDM", "stable_diffusion_v_1_4")
UNSEEN_GENERATORS = ("glide", "Midjourney", "wukong", "stable_diffusion_v_1_5")
_SYNSET_RE = re.compile(r"(n\d{8})")


def _extract_imagenet_synset(rel_path: str) -> str:
    m = _SYNSET_RE.search(rel_path)
    return m.group(1) if m else UNKNOWN


def _stream_both_classes_fast(
    shards: list[str],
    need_real: int,
    need_fake: int,
    old_names: set[str],
    out_real_dir: Path,
    out_fake_dir: Path,
    gen_group: str,
    gen: str,
    target_real: int,
    target_fake: int,
) -> list[dict[str, Any]]:
    """Stream real and fake images simultaneously from minimal shards (checking batch-0 label layout)."""
    collected: list[dict[str, Any]] = []
    out_real_dir.mkdir(parents=True, exist_ok=True)
    out_fake_dir.mkdir(parents=True, exist_ok=True)

    # Check existing valid files on disk first for resume
    real_items: list[dict[str, Any]] = []
    fake_items: list[dict[str, Any]] = []
    for cls_dir, lbl, lst, cap in [
        (out_real_dir, 0, real_items, target_real),
        (out_fake_dir, 1, fake_items, target_fake),
    ]:
        for ef in sorted(p for p in cls_dir.iterdir() if p.is_file() and p.stat().st_size > 0 and p.name not in old_names):
            if len(lst) >= cap:
                break
            st = inspect_image_file(ef)
            if st.decodable:
                lst.append({
                    "gen_group": gen_group, "generator": gen, "label": lbl,
                    "orig_rel_path": ef.name, "synset": _extract_imagenet_synset(ef.name),
                    "image_path": f"{gen}/{cls_dir.name}/{ef.name}", "abs_path": ef, "stats": st,
                })

    if len(real_items) >= target_real and len(fake_items) >= target_fake:
        return real_items + fake_items

    # Probe shard ordering: most generators have {0, 1} in shard 0; BigGAN has 1 in shard[0] & 0 in shard[-1]; ADM has 0 in shard[0] & 1 in shard[-1].
    candidate_shards = [shards[0]]
    if len(shards) > 1:
        candidate_shards.append(shards[-1])
        if len(shards) > 2:
            candidate_shards.append(shards[1])
            candidate_shards.append(shards[-2])

    for sh in candidate_shards:
        if len(real_items) >= target_real and len(fake_items) >= target_fake:
            break
        url = f"https://huggingface.co/datasets/{GENIMAGE_REPO_ID}/resolve/{GENIMAGE_REVISION}/{sh}"
        for attempt in range(4):
            try:
                with requests.get(url, stream=True, timeout=90) as r:
                    r.raise_for_status()
                    r.raw.decode_content = True
                    reader = pa.ipc.open_stream(r.raw)
                    first_batch = True
                    for batch in reader:
                        labels = batch["label"].to_pylist()
                        if first_batch:
                            first_batch = False
                            lbl_set = {int(x) for x in labels}
                            # Skip pure-single-class shard early if that class is already full!
                            if lbl_set == {0} and len(real_items) >= target_real:
                                break
                            if lbl_set == {1} and len(fake_items) >= target_fake:
                                break
                        paths = batch["image_path"].to_pylist()
                        blobs = batch["image"].to_pylist()
                        for p, b, lbl in zip(paths, blobs, labels):
                            ilbl = int(lbl)
                            if ilbl == 0 and len(real_items) >= target_real:
                                continue
                            if ilbl == 1 and len(fake_items) >= target_fake:
                                continue
                            fname = Path(str(p)).name
                            if fname in old_names:
                                continue
                            tdir = out_real_dir if ilbl == 0 else out_fake_dir
                            dest = tdir / fname
                            if not dest.exists() or dest.stat().st_size == 0:
                                dest.write_bytes(b)
                            st = inspect_image_file(dest)
                            if not st.decodable:
                                dest.unlink(missing_ok=True)
                                continue
                            item = {
                                "gen_group": gen_group, "generator": gen, "label": ilbl,
                                "orig_rel_path": str(p), "synset": _extract_imagenet_synset(str(p)),
                                "image_path": f"{gen}/{tdir.name}/{fname}", "abs_path": dest, "stats": st,
                            }
                            if ilbl == 0:
                                real_items.append(item)
                            else:
                                fake_items.append(item)
                            if len(real_items) >= target_real and len(fake_items) >= target_fake:
                                return real_items + fake_items
                break
            except Exception as exc:
                if len(real_items) >= target_real and len(fake_items) >= target_fake:
                    return real_items + fake_items
                if attempt == 3:
                    print(f"WARN shard {sh} error: {exc!r}")
                else:
                    time.sleep(2.0 * (attempt + 1))

    collected.extend(real_items)
    collected.extend(fake_items)
    return collected


def acquire_genimage_a6_partitions(
    cfg: dict[str, Any] | None = None,
    seen_per_gen_per_class: int = 620,
    unseen_per_gen_per_class: int = 260,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream ~6,800 fresh GenImage images from train shards and partition cleanly into train/val/cal/locked_test."""
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    out_root = Path(cfg["resolved_paths"]["data_processed"]) / "genimage_a6_v2"
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    out_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Check disk budget (~6,800 images ~ 1.4-2.0 GB; require 3.5 GB headroom keeping >=10 GB free)
    budget = check_disk_budget(out_root, required_bytes=int(3.5e9), min_free_after_gb=10.0)
    if not budget["within_budget"]:
        raise RuntimeError(f"Insufficient disk space on D: for GenImage A6 acquisition: {budget}")

    # Load previously inspected genimage_eval_v1 to forbid ANY filename/SHA-256/pHash overlap
    old_df = load_frozen_manifest(manifests_dir / "genimage_eval_v1.csv")
    old_shas = set(old_df["image_sha256"].astype(str))
    old_phashes = {h for h in old_df["perceptual_hash"].astype(str) if h != UNKNOWN and len(h) == 16}
    old_names = {Path(p).name for p in old_df["image_path"].astype(str)}

    api = HfApi()
    di = api.dataset_info(GENIMAGE_REPO_ID, files_metadata=True, revision=GENIMAGE_REVISION)

    raw_items: list[dict[str, Any]] = []
    for gen_group, gens, per_cls in [
        ("seen", SEEN_GENERATORS, seen_per_gen_per_class),
        ("unseen", UNSEEN_GENERATORS, unseen_per_gen_per_class),
    ]:
        fetch_n = per_cls + 40
        for gen in gens:
            shards = sorted(
                s.rfilename
                for s in di.siblings
                if s.rfilename.startswith(f"data/train/{gen}/") and s.rfilename.endswith(".arrow")
            )
            gen_items = _stream_both_classes_fast(
                shards=shards,
                need_real=per_cls,
                need_fake=per_cls,
                old_names=old_names,
                out_real_dir=out_root / gen / "0_real",
                out_fake_dir=out_root / gen / "1_fake",
                gen_group=gen_group,
                gen=gen,
                target_real=per_cls,
                target_fake=per_cls,
            )
            raw_items.extend(gen_items)

    # Strict deduplication by SHA-256, filename, and pHash <= 4 bits (also forbidding old genimage_eval_v1 hashes)
    seen_shas: dict[str, str] = {}
    seen_fnames: dict[str, str] = {}
    unique_items: list[dict[str, Any]] = []
    removed_exact = 0
    removed_old_overlap = 0

    for it in raw_items:
        sha = compute_file_sha256(it["abs_path"])
        ph = compute_image_phash(it["abs_path"])
        fname = Path(it["image_path"]).name
        it["sha256"] = sha
        it["phash"] = ph
        it["jpeg_qf_est"] = estimate_ijg_jpeg_quality(it["abs_path"]) if it["stats"].image_format == "JPEG" else None

        if sha in old_shas or ph in old_phashes or fname in old_names:
            removed_old_overlap += 1
            continue
        if sha in seen_shas or (it["label"] == 0 and fname in seen_fnames):
            removed_exact += 1
            continue
        seen_shas[sha] = it["image_path"]
        if it["label"] == 0:
            seen_fnames[fname] = it["image_path"]
        unique_items.append(it)

    near_pairs = find_near_duplicate_phash_pairs([it["phash"] for it in unique_items], max_hamming=4)
    drop_idx = {j for _, j, _ in near_pairs}
    clean_items = [it for idx, it in enumerate(unique_items) if idx not in drop_idx]

    # Stratified deterministic partitioning per (generator, label):
    # - SEEN: 70% train, 15% val_seen, 7.5% cal, 7.5% locked test_seen
    # - UNSEEN: 50% val_unseen, 50% locked test_unseen
    rng = np.random.default_rng(seed)
    by_gen_lbl: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for it in clean_items:
        by_gen_lbl[(it["gen_group"], it["generator"], it["label"])].append(it)

    part_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (grp, gen, lbl), items in sorted(by_gen_lbl.items()):
        idx = np.arange(len(items))
        rng.shuffle(idx)
        shuffled = [items[int(i)] for i in idx]
        n = len(shuffled)
        if grp == "seen":
            n_tr = int(round(0.70 * n))
            n_va = int(round(0.15 * n))
            n_cal = int(round(0.075 * n))
            part_buckets["train"].extend(shuffled[:n_tr])
            part_buckets["val_seen"].extend(shuffled[n_tr : n_tr + n_va])
            part_buckets["cal"].extend(shuffled[n_tr + n_va : n_tr + n_va + n_cal])
            part_buckets["test_seen"].extend(shuffled[n_tr + n_va + n_cal :])
        else:
            half = n // 2
            part_buckets["val_unseen"].extend(shuffled[:half])
            part_buckets["test_unseen"].extend(shuffled[half:])

    # Save versioned manifests cleanly preserving UNKNOWN for multimodal/text labels
    manifest_shas: dict[str, str] = {}
    part_summaries: dict[str, dict[str, Any]] = {}
    schema_split_map = {
        "train": "train",
        "val_seen": "val",
        "val_unseen": "val",
        "cal": "unassigned",
        "test_seen": "test",
        "test_unseen": "test",
    }

    for pname, items in part_buckets.items():
        rows = []
        for idx, it in enumerate(items):
            rec = UnifiedManifestRecord(
                sample_id=f"gena6_{pname}_{it['generator']}_{it['label']}_{idx:05d}",
                dataset_source="GenImage_A6_train_shards",
                dataset_version=f"{GENIMAGE_REPO_ID}@{GENIMAGE_REVISION[:12]}",
                image_path=it["image_path"],
                caption=None,
                original_image_id=Path(it["image_path"]).stem,
                original_caption_id=UNKNOWN,
                content_group_id=f"gena6_grp_{it['sha256'][:12]}",
                image_origin_label=it["label"],
                visual_manipulation_label=UNKNOWN,
                textual_manipulation_label=UNKNOWN,
                overall_manipulation_label=UNKNOWN,
                image_text_consistency_label=UNKNOWN,
                manipulation_category="real_natural" if it["label"] == 0 else "synthetic_generated",
                generator_name=f"real:{it['generator']}" if it["label"] == 0 else it["generator"],
                annotation_availability={
                    "image_origin": True,
                    "visual_manipulation": False,
                    "textual_manipulation": False,
                    "overall_manipulation": False,
                    "image_text_consistency": False,
                    "factual_credibility": False,
                },
                image_sha256=it["sha256"],
                perceptual_hash=it["phash"],
                split=schema_split_map[pname],
            )
            d = rec.to_dict()
            d["annotation_availability"] = json.dumps(d["annotation_availability"], sort_keys=True)
            d["partition"] = pname
            d["generator_family"] = it["generator"]
            d["gen_group"] = it["gen_group"]
            d["synset"] = it["synset"]
            d["image_format"] = it["stats"].image_format
            d["width"] = it["stats"].width
            d["height"] = it["stats"].height
            d["jpeg_qf_est"] = it["jpeg_qf_est"]
            rows.append(d)

        out_csv = manifests_dir / f"genimage_a6_{pname}_v2.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
        manifest_shas[pname] = compute_file_sha256(out_csv)
        part_summaries[pname] = {
            "count": len(items),
            "real_0": sum(1 for x in items if x["label"] == 0),
            "fake_1": sum(1 for x in items if x["label"] == 1),
            "generators": dict(Counter(x["generator"] for x in items)),
            "unique_synsets_real": len({x["synset"] for x in items if x["label"] == 0 and x["synset"] != UNKNOWN}),
            "unique_synsets_fake": len({x["synset"] for x in items if x["label"] == 1 and x["synset"] != UNKNOWN}),
            "sha256": manifest_shas[pname],
        }

    # Format/resolution/compression bias audit across seen & unseen subsets
    real_all = [it for it in clean_items if it["label"] == 0]
    fake_all = [it for it in clean_items if it["label"] == 1]
    disk_after = check_disk_budget(out_root, required_bytes=0, min_free_after_gb=10.0)

    audit = {
        "source_repo": GENIMAGE_REPO_ID,
        "pinned_revision": GENIMAGE_REVISION,
        "shards_source": "data/train/<generator>/ (strictly separate from data/test/ used in genimage_eval_v1.csv)",
        "seen_generators": list(SEEN_GENERATORS),
        "unseen_generators": list(UNSEEN_GENERATORS),
        "total_clean_images": len(clean_items),
        "dedup_stats": {
            "raw_streamed": len(raw_items),
            "removed_old_genimage_eval_overlap": removed_old_overlap,
            "removed_exact_sha_or_filename_dups": removed_exact,
            "removed_near_phash_dups": len(drop_idx),
        },
        "bias_profile": {
            "real_formats": dict(Counter(x["stats"].image_format for x in real_all)),
            "fake_formats": dict(Counter(x["stats"].image_format for x in fake_all)),
            "real_median_wh": f"{int(np.median([x['stats'].width for x in real_all]))}x{int(np.median([x['stats'].height for x in real_all]))}",
            "fake_median_wh": f"{int(np.median([x['stats'].width for x in fake_all]))}x{int(np.median([x['stats'].height for x in fake_all]))}",
            "real_jpeg_qf_median": int(np.median([x["jpeg_qf_est"] for x in real_all if x["jpeg_qf_est"] is not None])),
            "sub_224_real": sum(1 for x in real_all if min(x["stats"].width, x["stats"].height) < 224),
            "sub_224_fake": sum(1 for x in fake_all if min(x["stats"].width, x["stats"].height) < 224),
        },
        "partitions": part_summaries,
        "disk_free_after_gb": disk_after["current_free_gb"],
    }
    with open(reports_dir / "a6_genimage_acquisition_and_bias_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return {
        "total_clean": len(clean_items),
        "partitions": {k: v["count"] for k, v in part_summaries.items()},
        "disk_free_after_gb": disk_after["current_free_gb"],
    }


if __name__ == "__main__":
    print("A6_GENIMAGE_ACQUIRE_DONE:", json.dumps(acquire_genimage_a6_partitions(load_config())))
