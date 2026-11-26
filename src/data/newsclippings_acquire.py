"""Targeted, leakage-free NewsCLIPpings consistency dataset acquisition (Phase A5).

Reuses VisualNews images already stored locally inside D:\\VeritasAI\\data\\raw\\dgm4\\origin\\*.zip
without downloading the external VisualNews dataset. Uses official NewsCLIPpings annotations
(`merged_balanced` prioritized, supplemented by the remaining official sub-splits from
`g-luo/news_clippings` when `merged_balanced`-only local matches fall below 2,000-3,000 pairs).
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import configure_local_caches, load_config
from src.data.dedup import (
    _UnionFind,
    compute_file_sha256,
    compute_image_phash,
    find_near_duplicate_phash_pairs,
    normalize_caption_for_dedup,
)
from src.data.dgm4_acquire import check_disk_budget
from src.data.eligibility import extract_donor_id
from src.data.preprocess import inspect_image_file, normalize_caption
from src.data.schema import UNKNOWN, UnifiedManifestRecord

NC_BASE_URL = "https://huggingface.co/g-luo/news-clippings/resolve/main/data"
NC_SUBSPLITS = (
    "merged_balanced",
    "person_sbert_text_text",
    "scene_resnet_place",
    "semantics_clip_text_image",
    "semantics_clip_text_text",
)
NC_METHOD_NAMES = {
    0: "semantics_clip_text_image",
    1: "semantics_clip_text_text",
    2: "scene_resnet_place",
    3: "person_sbert_text_text",
}


def _ensure_nc_annotation_jsons(nc_raw_dir: Path) -> None:
    """Ensure official NewsCLIPpings JSON indices exist locally."""
    for sp in NC_SUBSPLITS:
        sp_dir = nc_raw_dir / "data" / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("train.json", "val.json", "test.json"):
            dest = sp_dir / fn
            if not dest.exists() or dest.stat().st_size == 0:
                r = requests.get(f"{NC_BASE_URL}/{sp}/{fn}", timeout=120)
                r.raise_for_status()
                dest.write_bytes(r.content)


def _load_verite_exclusion_captions(raw_dir: Path) -> set[str]:
    """Load normalized VERITE captions from local VERITE.zip metadata for exclusion only."""
    zpath = raw_dir / "verite_meta" / "VERITE.zip"
    if not zpath.exists():
        vr = requests.get("https://zenodo.org/api/records/10474450/files/VERITE.zip/content", timeout=30)
        vr.raise_for_status()
        zpath.parent.mkdir(parents=True, exist_ok=True)
        zpath.write_bytes(vr.content)

    caps: set[str] = set()
    with zipfile.ZipFile(zpath) as zf:
        for csv_name in ("VERITE/VERITE.csv", "VERITE/VERITE_articles.csv"):
            if csv_name not in zf.namelist():
                continue
            text_stream = io.StringIO(zf.read(csv_name).decode("utf-8", errors="replace"))
            reader = csv.DictReader(text_stream)
            for row in reader:
                for col in ("caption", "true_caption", "false_caption"):
                    val = row.get(col)
                    if val:
                        ck = normalize_caption_for_dedup(val)
                        if len(ck) >= 12:
                            caps.add(ck)
    return caps


def _load_dgm4_exclusion_sets(manifests_dir: Path) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Collect VisualNews IDs, donors, SHA-256, pHash, and normalized captions across ALL frozen DGM4 splits."""
    all_ids: set[str] = set()
    val_cal_test_ids: set[str] = set()
    all_shas: set[str] = set()
    all_phashes: set[str] = set()
    all_caps: set[str] = set()

    vct_files = {"dgm4_val_dgm4_v1.csv", "dgm4_cal_clean_v1.csv", "dgm4_test_dgm4_v1.csv"}
    all_files = sorted(
        list(vct_files) + ["pilot_train_v1.csv", "dgm4_eligible_train_v1.csv"]
    )
    for fname in all_files:
        p = manifests_dir / fname
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype=str)
        ids = set(df["original_image_id"].astype(str)) | set(df["original_caption_id"].astype(str))
        for ip in df["image_path"].astype(str):
            d = extract_donor_id(ip)
            if d is not None:
                ids.add(d)
        all_ids |= ids
        if fname in vct_files:
            val_cal_test_ids |= ids
        if "image_sha256" in df.columns:
            all_shas |= {s for s in df["image_sha256"].astype(str) if s != UNKNOWN}
        if "perceptual_hash" in df.columns:
            all_phashes |= {h for h in df["perceptual_hash"].astype(str) if h != UNKNOWN and len(h) == 16}
        if "caption" in df.columns:
            for c in df["caption"].fillna("").tolist():
                ck = normalize_caption_for_dedup(c)
                if len(ck) >= 12:
                    all_caps.add(ck)

    all_ids.discard(UNKNOWN)
    val_cal_test_ids.discard(UNKNOWN)
    return all_ids, val_cal_test_ids, all_shas, all_phashes, all_caps


def _build_local_visualnews_index(raw_dgm4_dir: Path) -> tuple[dict[int, tuple[str, str]], dict[str, Path]]:
    """Map VisualNews ID -> (relative origin image path, original caption) and zip path lookup."""
    orig_dir = raw_dgm4_dir / "origin"
    zip_member_to_archive: dict[str, Path] = {}
    for zp in sorted(orig_dir.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for member in zf.namelist():
                if not member.endswith("/"):
                    zip_member_to_archive[member] = zp

    id_to_orig: dict[int, tuple[str, str]] = {}
    for mf in ("train.json", "val.json", "test.json"):
        meta_path = raw_dgm4_dir / "metadata" / mf
        rows = json.loads(meta_path.read_text(encoding="utf-8"))
        for r in rows:
            if r.get("fake_cls") == "orig":
                rel = str(r["image"]).replace("DGM4/origin/", "")
                if rel in zip_member_to_archive:
                    id_to_orig[int(r["id"])] = (rel, str(r["text"]))
    return id_to_orig, zip_member_to_archive


def acquire_newsclippings_subset(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build leakage-audited, group-split, frozen NewsCLIPpings v1 manifests (~2,600-2,800 pairs)."""
    cfg = cfg or load_config()
    configure_local_caches(cfg)
    raw_dir = Path(cfg["resolved_paths"]["data_raw"])
    proc_dir = Path(cfg["resolved_paths"]["data_processed"]) / "newsclippings_subset"
    img_out_dir = proc_dir / "images"
    manifests_dir = Path(cfg["resolved_paths"]["manifests"])
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    img_out_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    budget = check_disk_budget(proc_dir, required_bytes=int(500e6), min_free_after_gb=10.0)
    if not budget["within_budget"]:
        raise RuntimeError(f"Insufficient free space on D: drive: {budget}")

    nc_raw_dir = raw_dir / "news_clippings"
    _ensure_nc_annotation_jsons(nc_raw_dir)
    verite_caps = _load_verite_exclusion_captions(raw_dir)
    dgm4_all_ids, dgm4_vct_ids, dgm4_shas, dgm4_phashes, dgm4_caps = _load_dgm4_exclusion_sets(manifests_dir)
    id_to_orig, zip_member_to_archive = _build_local_visualnews_index(raw_dir / "dgm4")

    # 1. Measure merged_balanced-only local shortfall vs 4-subsplit resolution
    merged_only_stats: dict[str, dict[str, int]] = {}
    raw_candidates: list[dict[str, Any]] = []
    seen_pair_keys: set[tuple[int, int, int]] = set()

    for split_name in ("train", "val", "test"):
        fn = f"{split_name}.json"
        for sp in NC_SUBSPLITS:
            payload = json.loads((nc_raw_dir / "data" / sp / fn).read_text(encoding="utf-8"))
            anns = payload["annotations"]
            if sp == "merged_balanced":
                mb_local_vct = [
                    a for a in anns
                    if int(a["id"]) in id_to_orig
                    and int(a["image_id"]) in id_to_orig
                    and str(a["id"]) not in dgm4_vct_ids
                    and str(a["image_id"]) not in dgm4_vct_ids
                ]
                mb_local_strict = [
                    a for a in mb_local_vct
                    if str(a["id"]) not in dgm4_all_ids and str(a["image_id"]) not in dgm4_all_ids
                ]
                merged_only_stats[split_name] = {
                    "official_total": len(anns),
                    "local_disjoint_from_dgm4_vct_match": sum(1 for a in mb_local_vct if not a["falsified"]),
                    "local_disjoint_from_dgm4_vct_mismatch": sum(1 for a in mb_local_vct if a["falsified"]),
                    "local_disjoint_from_all_dgm4_match": sum(1 for a in mb_local_strict if not a["falsified"]),
                    "local_disjoint_from_all_dgm4_mismatch": sum(1 for a in mb_local_strict if a["falsified"]),
                }

            for a in anns:
                cid = int(a["id"])
                iid = int(a["image_id"])
                label = 1 if bool(a["falsified"]) else 0
                if cid not in id_to_orig or iid not in id_to_orig:
                    continue
                # Strict DGM4 + VERITE exclusion
                if str(cid) in dgm4_all_ids or str(iid) in dgm4_all_ids:
                    continue
                norm_c = normalize_caption_for_dedup(id_to_orig[cid][1])
                norm_img_orig_c = normalize_caption_for_dedup(id_to_orig[iid][1])
                if norm_c in dgm4_caps or norm_c in verite_caps or norm_img_orig_c in verite_caps:
                    continue
                if len(norm_c) < 12:
                    continue

                pk = (cid, iid, label)
                if pk in seen_pair_keys:
                    continue
                seen_pair_keys.add(pk)

                if sp == "merged_balanced":
                    src_method = NC_METHOD_NAMES.get(int(a.get("source_dataset", -1)), "merged_balanced")
                    in_merged_balanced = True
                else:
                    src_method = sp
                    in_merged_balanced = False

                raw_candidates.append(
                    {
                        "official_split": split_name,
                        "source_split_file": sp,
                        "in_merged_balanced": in_merged_balanced,
                        "negative_method": src_method if label == 1 else "matched_original",
                        "similarity_score": float(a.get("similarity_score", 1.0)),
                        "caption_id": cid,
                        "image_id": iid,
                        "label": label,
                        "orig_img_rel": id_to_orig[iid][0],
                        "caption_raw": id_to_orig[cid][1],
                        "norm_cap": norm_c,
                    }
                )

    # 2. Enforce zero cross-official-split overlap on caption_id, image_id, or norm_cap
    split_sets: dict[str, set[str]] = defaultdict(set)
    for row in raw_candidates:
        sp = row["official_split"]
        split_sets[sp].add(f"id:{row['caption_id']}")
        split_sets[sp].add(f"id:{row['image_id']}")
        split_sets[sp].add(f"cap:{row['norm_cap']}")

    cross_split_keys = (
        (split_sets["train"] & split_sets["val"])
        | (split_sets["train"] & split_sets["test"])
        | (split_sets["val"] & split_sets["test"])
    )
    filtered: list[dict[str, Any]] = [
        r for r in raw_candidates
        if f"id:{r['caption_id']}" not in cross_split_keys
        and f"id:{r['image_id']}" not in cross_split_keys
        and f"cap:{r['norm_cap']}" not in cross_split_keys
    ]

    # 3. Within each official split, organize paired/contrasting sets and connected components
    def _build_split_components(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_cid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_cid[r["caption_id"]].append(r)

        # Keep clean 1-to-1 contrasting couples per caption_id whenever both matched (0) and mismatched (1) exist;
        # avoid duplicate mismatches for the same caption_id so each caption contributes clean balanced signals.
        couples: list[dict[str, Any]] = []
        for cid, items in by_cid.items():
            matches = [it for it in items if it["label"] == 0]
            mismatches = [it for it in items if it["label"] == 1]
            if not matches or not mismatches:
                continue
            # Prefer merged_balanced / person / scene negatives first, then highest similarity score (hardest semantic negative)
            method_prio = {
                "person_sbert_text_text": 0,
                "scene_resnet_place": 1,
                "semantics_clip_text_image": 2,
                "semantics_clip_text_text": 3,
            }
            mismatches.sort(
                key=lambda x: (
                    0 if x["in_merged_balanced"] else 1,
                    method_prio.get(x["negative_method"], 9),
                    -x["similarity_score"],
                    x["image_id"],
                )
            )
            chosen_m = matches[0]
            chosen_f = mismatches[0]
            couples.append({"matched": chosen_m, "mismatched": chosen_f})

        # Connected-component union-find over shared image_id, caption_id, and norm_cap across couples
        n = len(couples)
        uf = _UnionFind(n)
        by_key: dict[str, list[int]] = defaultdict(list)
        for idx, cp in enumerate(couples):
            for r in (cp["matched"], cp["mismatched"]):
                by_key[f"id:{r['caption_id']}"].append(idx)
                by_key[f"id:{r['image_id']}"].append(idx)
                by_key[f"cap:{r['norm_cap']}"].append(idx)
        for idxs in by_key.values():
            for other in idxs[1:]:
                uf.union(idxs[0], other)

        comps: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for idx, cp in enumerate(couples):
            comps[uf.find(idx)].append(cp)

        # Convert to sortable component records
        out_comps = []
        for c_items in comps.values():
            methods = {it["mismatched"]["negative_method"] for it in c_items}
            has_mb = any(it["mismatched"]["in_merged_balanced"] for it in c_items)
            has_same_img_contrast = len(c_items) > 1
            anchor = min(it["matched"]["caption_id"] for it in c_items)
            # Prioritize rare person/scene components, merged_balanced, multi-couple contrasting components, then stratified semantics
            if "person_sbert_text_text" in methods:
                prio = 0
            elif "scene_resnet_place" in methods:
                prio = 1
            elif has_mb:
                prio = 2
            elif has_same_img_contrast:
                prio = 3
            else:
                prio = 4
            out_comps.append(
                {
                    "anchor": anchor,
                    "prio": prio,
                    "methods": sorted(methods),
                    "mean_sim": float(np.mean([it["mismatched"]["similarity_score"] for it in c_items])),
                    "couples": c_items,
                }
            )
        return out_comps

    split_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in filtered:
        split_rows[r["official_split"]].append(r)

    comps_train = _build_split_components(split_rows["train"])
    comps_val = _build_split_components(split_rows["val"])
    comps_test = _build_split_components(split_rows["test"])

    def _select_components(
        comps: list[dict[str, Any]],
        target_pairs: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rng = np.random.default_rng(seed)
        # Keep deterministic priority buckets but randomize within priority=4 so semantics_clip_text_image & clip_text_text mix evenly
        buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for c in comps:
            buckets[c["prio"]].append(c)
        ordered: list[dict[str, Any]] = []
        for p in sorted(buckets.keys()):
            b = buckets[p]
            b.sort(key=lambda x: x["anchor"])
            if p >= 2:
                perm = rng.permutation(len(b))
                b = [b[int(i)] for i in perm]
            ordered.extend(b)

        chosen_rows: list[dict[str, Any]] = []
        chosen_idx: set[int] = set()
        for idx, c in enumerate(ordered):
            if len(chosen_rows) >= target_pairs:
                break
            for cp in c["couples"]:
                chosen_rows.append(cp["matched"])
                chosen_rows.append(cp["mismatched"])
            chosen_idx.add(idx)
        remaining = [c for idx, c in enumerate(ordered) if idx not in chosen_idx]
        return chosen_rows, remaining

    # Target: ~1,500 train, ~450 val, ~350 cal (from official val components!), ~500 test -> ~2,800 total pairs
    sel_train, _ = _select_components(comps_train, target_pairs=1500, seed=42)
    sel_val, rem_val_comps = _select_components(comps_val, target_pairs=450, seed=43)
    sel_cal, _ = _select_components(rem_val_comps, target_pairs=350, seed=44)
    sel_test, _ = _select_components(comps_test, target_pairs=500, seed=45)

    partitioned = (
        [("train", r) for r in sel_train]
        + [("val", r) for r in sel_val]
        + [("cal", r) for r in sel_cal]
        + [("test", r) for r in sel_test]
    )

    # 4. Extract required VisualNews images cleanly from local DGM4 origin/*.zip and validate hashes
    needed_rel_paths = {r["orig_img_rel"] for _, r in partitioned}
    by_archive: dict[Path, list[str]] = defaultdict(list)
    for rel in sorted(needed_rel_paths):
        by_archive[zip_member_to_archive[rel]].append(rel)

    for zp, members in by_archive.items():
        with zipfile.ZipFile(zp) as zf:
            for member in members:
                dest = img_out_dir / member
                if not dest.exists() or dest.stat().st_size == 0:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(member))

    img_meta_cache: dict[str, dict[str, Any]] = {}
    for rel in sorted(needed_rel_paths):
        dest = img_out_dir / rel
        st = inspect_image_file(dest)
        sha = compute_file_sha256(dest) if st.decodable else UNKNOWN
        ph = compute_image_phash(dest) if st.decodable else UNKNOWN
        img_meta_cache[rel] = {"decodable": st.decodable, "sha256": sha, "phash": ph, "width": st.width, "height": st.height}

    # Drop any partition entries whose image overlaps DGM4 hashes OR fails decode
    valid_partitioned: list[tuple[str, dict[str, Any]]] = []
    dgm4_hash_collisions = 0
    for part, r in partitioned:
        imeta = img_meta_cache[r["orig_img_rel"]]
        if not imeta["decodable"]:
            continue
        if imeta["sha256"] in dgm4_shas or imeta["phash"] in dgm4_phashes:
            dgm4_hash_collisions += 1
            continue
        r["image_sha256"] = imeta["sha256"]
        r["perceptual_hash"] = imeta["phash"]
        r["partition"] = part
        valid_partitioned.append((part, r))

    # 5. Assign connected content_group_id across ALL valid pairs (id, image_id, sha256, phash<=4, norm_cap)
    # Remove any rare cross-partition near-pHash edge components (protecting test > cal > val > train priority)
    n_tot = len(valid_partitioned)
    uf_all = _UnionFind(n_tot)
    key_map: dict[str, list[int]] = defaultdict(list)
    for idx, (_, r) in enumerate(valid_partitioned):
        key_map[f"cid:{r['caption_id']}"].append(idx)
        key_map[f"iid:{r['image_id']}"].append(idx)
        key_map[f"sha:{r['image_sha256']}"].append(idx)
        key_map[f"ph:{r['perceptual_hash']}"].append(idx)
        key_map[f"cap:{r['norm_cap']}"].append(idx)
    for idxs in key_map.values():
        for other in idxs[1:]:
            uf_all.union(idxs[0], other)

    near_pairs = find_near_duplicate_phash_pairs(
        [r["perceptual_hash"] for _, r in valid_partitioned],
        max_hamming=4,
    )
    for i, j, _ in near_pairs:
        uf_all.union(i, j)

    comp_indices: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_tot):
        comp_indices[uf_all.find(idx)].append(idx)

    # If a connected component spans >1 partition (e.g., via near-pHash), keep the single highest-priority partition
    part_rank = {"test": 0, "cal": 1, "val": 2, "train": 3}
    final_rows: list[tuple[str, dict[str, Any], str]] = []
    cross_part_dropped = 0
    for idxs in comp_indices.values():
        parts_present = {valid_partitioned[i][0] for i in idxs}
        keep_part = min(parts_present, key=lambda p: part_rank[p])
        anchor = min(min(valid_partitioned[i][1]["caption_id"], valid_partitioned[i][1]["image_id"]) for i in idxs)
        gid = f"nc_grp_{anchor}"
        for i in idxs:
            p, r = valid_partitioned[i]
            if p == keep_part:
                final_rows.append((p, r, gid))
            else:
                cross_part_dropped += 1

    # 6. Build UnifiedManifestRecord objects and write split manifests
    records_by_part: dict[str, list[UnifiedManifestRecord]] = defaultdict(list)
    extra_cols_by_sid: dict[str, dict[str, Any]] = {}

    for seq_idx, (part, r, gid) in enumerate(final_rows):
        sid = f"nc_{part}_{r['caption_id']}_{r['image_id']}_{r['label']}"
        schema_split = part if part in {"train", "val", "test"} else "unassigned"
        rec = UnifiedManifestRecord(
            sample_id=sid,
            dataset_source="NewsCLIPpings",
            dataset_version="g-luo/news_clippings@merged_balanced+4subsplits",
            image_path=f"images/{r['orig_img_rel']}",
            caption=normalize_caption(r["caption_raw"]),
            original_image_id=str(r["image_id"]),
            original_caption_id=str(r["caption_id"]),
            content_group_id=gid,
            image_origin_label=0,
            visual_manipulation_label=UNKNOWN,
            textual_manipulation_label=UNKNOWN,
            overall_manipulation_label=UNKNOWN,
            image_text_consistency_label=int(r["label"]),
            manipulation_category="consistent_match" if r["label"] == 0 else r["negative_method"],
            generator_name=f"visualnews:{r['orig_img_rel'].split('/')[0]}",
            annotation_availability={
                "image_origin": True,
                "visual_manipulation": False,
                "textual_manipulation": False,
                "overall_manipulation": False,
                "image_text_consistency": True,
                "factual_credibility": False,
            },
            image_sha256=r["image_sha256"],
            perceptual_hash=r["perceptual_hash"],
            split=schema_split,
        )
        records_by_part[part].append(rec)
        extra_cols_by_sid[sid] = {
            "partition": part,
            "official_split": r["official_split"],
            "source_split_file": r["source_split_file"],
            "in_merged_balanced": r["in_merged_balanced"],
            "similarity_score": round(float(r["similarity_score"]), 4),
        }

    manifest_shas: dict[str, str] = {}
    for part in ("train", "val", "cal", "test"):
        out_csv = manifests_dir / f"newsclippings_{part}_v1.csv"
        recs = records_by_part[part]
        rows_df = []
        for rec in recs:
            d = rec.to_dict()
            d["annotation_availability"] = json.dumps(d["annotation_availability"], sort_keys=True)
            d.update(extra_cols_by_sid[rec.sample_id])
            rows_df.append(d)
        df_out = pd.DataFrame(rows_df)
        df_out.to_csv(out_csv, index=False, encoding="utf-8")
        manifest_shas[part] = compute_file_sha256(out_csv)

    # 7. Rigorous cross-partition leakage check
    def _part_key_sets(recs: list[UnifiedManifestRecord]) -> dict[str, set[str]]:
        return {
            "content_group_id": {r.content_group_id for r in recs},
            "original_image_id": {r.original_image_id for r in recs},
            "original_caption_id": {r.original_caption_id for r in recs},
            "image_sha256": {r.image_sha256 for r in recs},
            "perceptual_hash": {r.perceptual_hash for r in recs},
            "caption_norm": {normalize_caption_for_dedup(r.caption) for r in recs},
        }

    p_sets = {p: _part_key_sets(records_by_part[p]) for p in ("train", "val", "cal", "test")}
    cross_overlaps: dict[str, dict[str, int]] = {}
    total_cross_violations = 0
    for i, a in enumerate(("train", "val", "cal", "test")):
        for b in ("train", "val", "cal", "test")[i + 1 :]:
            pair_k = f"{a}_vs_{b}"
            cross_overlaps[pair_k] = {}
            for k in p_sets[a]:
                inter = len(p_sets[a][k] & p_sets[b][k])
                cross_overlaps[pair_k][k] = inter
                total_cross_violations += inter
    assert total_cross_violations == 0, f"Cross-partition leakage detected: {cross_overlaps}"

    # Verify zero DGM4 and VERITE overlap
    all_nc_recs = [r for recs in records_by_part.values() for r in recs]
    all_nc_ids = {r.original_image_id for r in all_nc_recs} | {r.original_caption_id for r in all_nc_recs}
    all_nc_shas = {r.image_sha256 for r in all_nc_recs}
    all_nc_phashes = {r.perceptual_hash for r in all_nc_recs}
    all_nc_caps = {normalize_caption_for_dedup(r.caption) for r in all_nc_recs}

    # Count contrasting pairs within each partition
    contrasting_summary: dict[str, dict[str, int]] = {}
    dist_summary: dict[str, dict[str, Any]] = {}
    for p in ("train", "val", "cal", "test"):
        recs = records_by_part[p]
        cap_lbls: dict[str, set[int]] = defaultdict(set)
        img_lbls: dict[str, set[int]] = defaultdict(set)
        for r in recs:
            cap_lbls[r.original_caption_id].add(int(r.image_text_consistency_label))
            img_lbls[r.original_image_id].add(int(r.image_text_consistency_label))
        contrasting_summary[p] = {
            "same_caption_contrasting_groups": sum(1 for s in cap_lbls.values() if s == {0, 1}),
            "same_image_contrasting_groups": sum(1 for s in img_lbls.values() if s == {0, 1}),
        }
        dist_summary[p] = {
            "total_pairs": len(recs),
            "unique_images": len({r.original_image_id for r in recs}),
            "unique_captions": len({r.original_caption_id for r in recs}),
            "matched_0": sum(1 for r in recs if r.image_text_consistency_label == 0),
            "mismatched_1": sum(1 for r in recs if r.image_text_consistency_label == 1),
            "negative_methods": dict(Counter(r.manipulation_category for r in recs if r.image_text_consistency_label == 1)),
            "outlets": dict(Counter(r.generator_name for r in recs)),
            "manifest_sha256": manifest_shas[p],
        }

    disk_after = check_disk_budget(proc_dir, required_bytes=0, min_free_after_gb=10.0)

    acq_report = {
        "official_repository": "https://github.com/g-luo/news_clippings",
        "license_and_terms": (
            "NewsCLIPpings annotations inherit VisualNews dataset terms (academic / non-commercial research use); "
            "underlying news imagery remains subject to BBC, The Guardian, USA Today, and The Washington Post copyrights."
        ),
        "visualnews_download_avoided": True,
        "local_visualnews_orig_ids_available": len(id_to_orig),
        "merged_balanced_only_local_shortfall": merged_only_stats,
        "shortfall_resolution": (
            "Using merged_balanced alone against local DGM4/origin archives yielded only 1,066 strictly DGM4-disjoint balanced pairs "
            "(or 1,380 excluding DGM4 eval/cal only), short of the 2,000-3,000 target. Incorporating the remaining official "
            "g-luo/news_clippings splits (person_sbert_text_text, scene_resnet_place, semantics_clip_text_image, semantics_clip_text_text) "
            "resolved 100% locally via DGM4/origin/*.zip with zero external VisualNews image downloads."
        ),
        "total_selected_pairs": len(all_nc_recs),
        "total_unique_extracted_images": len({r.original_image_id for r in all_nc_recs}),
        "total_unique_captions": len({r.original_caption_id for r in all_nc_recs}),
        "partition_distributions": dist_summary,
        "contrasting_pairs_retained": contrasting_summary,
        "disk_free_after_gb": disk_after["current_free_gb"],
    }
    leak_report = {
        "dgm4_id_overlap_count": len(all_nc_ids & dgm4_all_ids),
        "dgm4_sha256_overlap_count": len(all_nc_shas & dgm4_shas),
        "dgm4_phash_overlap_count": len(all_nc_phashes & dgm4_phashes),
        "dgm4_norm_caption_overlap_count": len(all_nc_caps & dgm4_caps),
        "verite_norm_caption_overlap_count": len(all_nc_caps & verite_caps),
        "dgm4_hash_collisions_dropped_before_grouping": dgm4_hash_collisions,
        "cross_partition_phash_edges_resolved": cross_part_dropped,
        "cross_partition_overlaps": cross_overlaps,
        "total_cross_partition_violations": total_cross_violations,
        "leakage_free": (
            len(all_nc_ids & dgm4_all_ids) == 0
            and len(all_nc_shas & dgm4_shas) == 0
            and len(all_nc_phashes & dgm4_phashes) == 0
            and len(all_nc_caps & dgm4_caps) == 0
            and len(all_nc_caps & verite_caps) == 0
            and total_cross_violations == 0
        ),
    }

    with open(reports_dir / "newsclippings_acquisition_report.json", "w", encoding="utf-8") as f:
        json.dump(acq_report, f, indent=2)
    with open(reports_dir / "newsclippings_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(leak_report, f, indent=2)

    return {
        "total_pairs": len(all_nc_recs),
        "partitions": {p: dist_summary[p]["total_pairs"] for p in ("train", "val", "cal", "test")},
        "leakage_free": leak_report["leakage_free"],
        "disk_free_after_gb": disk_after["current_free_gb"],
    }


if __name__ == "__main__":
    print("NEWSCLIPPINGS_ACQUIRE_DONE:", json.dumps(acquire_newsclippings_subset(load_config())))
