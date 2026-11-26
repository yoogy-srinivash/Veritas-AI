"""Deduplication, perceptual-hash clustering, content grouping, and leakage assertions."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import imagehash
from PIL import Image

from src.data.preprocess import normalize_caption
from src.data.schema import UNKNOWN, UnifiedManifestRecord

_PUNCT_SPACE_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest for an image or data file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_image_phash(image_path: str | Path) -> str:
    """Compute 64-bit perceptual hash hex string for near-duplicate image detection."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        return str(imagehash.phash(img))


def normalize_caption_for_dedup(caption: str | None) -> str:
    """Return a canonical lowercase alphanumeric caption key for duplicate detection."""
    s = normalize_caption(caption).lower()
    s = _PUNCT_SPACE_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def _hamming_hex64(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def find_near_duplicate_phash_pairs(
    phashes: list[str],
    max_hamming: int = 4,
) -> list[tuple[int, int, int]]:
    """Find near-duplicate 64-bit pHash pairs in sub-quadratic time via 4x16-bit band indexing."""
    buckets: dict[tuple[int, str], list[int]] = defaultdict(list)
    for idx, ph in enumerate(phashes):
        if not ph or ph == UNKNOWN or len(ph) != 16:
            continue
        for band in range(4):
            buckets[(band, ph[band * 4 : (band + 1) * 4])].append(idx)

    seen: set[tuple[int, int]] = set()
    matches: list[tuple[int, int, int]] = []
    for indices in buckets.values():
        if len(indices) < 2 or len(indices) > 500:
            # Skip pathological uniform-hash buckets (e.g., blank images) from all-pairs blowup,
            # though exact hash matches are still grouped via exact key map.
            continue
        for i_pos in range(len(indices)):
            i = indices[i_pos]
            for j_pos in range(i_pos + 1, len(indices)):
                j = indices[j_pos]
                pair = (i, j) if i < j else (j, i)
                if pair in seen:
                    continue
                seen.add(pair)
                dist = _hamming_hex64(phashes[i], phashes[j])
                if dist <= max_hamming:
                    matches.append((pair[0], pair[1], dist))
    return matches


def assign_connected_content_groups(
    records: list[UnifiedManifestRecord],
    max_phash_hamming: int = 4,
    group_by_caption_duplicates: bool = True,
) -> dict[str, Any]:
    """Group related variants, exact/near-duplicate images, and shared IDs into connected components.

    Mutates ``record.content_group_id`` in place and returns a summary dictionary.
    """
    n = len(records)
    uf = _UnionFind(n)

    by_orig_img: dict[str, list[int]] = defaultdict(list)
    by_sha: dict[str, list[int]] = defaultdict(list)
    by_phash: dict[str, list[int]] = defaultdict(list)
    by_cap: dict[str, list[int]] = defaultdict(list)

    for idx, rec in enumerate(records):
        if rec.original_image_id and rec.original_image_id != UNKNOWN:
            by_orig_img[rec.original_image_id].append(idx)
        if rec.image_sha256 and rec.image_sha256 != UNKNOWN:
            by_sha[rec.image_sha256].append(idx)
        if rec.perceptual_hash and rec.perceptual_hash != UNKNOWN:
            by_phash[rec.perceptual_hash].append(idx)
        if group_by_caption_duplicates:
            ckey = normalize_caption_for_dedup(rec.caption)
            if len(ckey) >= 12:
                by_cap[ckey].append(idx)

    for mapping in (by_orig_img, by_sha, by_phash, by_cap):
        for idxs in mapping.values():
            if len(idxs) > 1:
                first = idxs[0]
                for other in idxs[1:]:
                    uf.union(first, other)

    near_pairs = find_near_duplicate_phash_pairs(
        [r.perceptual_hash for r in records],
        max_hamming=max_phash_hamming,
    )
    for i, j, _ in near_pairs:
        uf.union(i, j)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_map[uf.find(idx)].append(idx)

    for comp_idxs in comp_map.values():
        # Deterministic canonical group ID anchored on sorted original_image_id
        anchor = min(records[i].original_image_id for i in comp_idxs)
        gid = f"grp_{anchor}"
        for i in comp_idxs:
            records[i].content_group_id = gid

    exact_sha_dups = sum(1 for v in by_sha.values() if len(v) > 1)
    exact_phash_dups = sum(1 for v in by_phash.values() if len(v) > 1)
    cap_dups = sum(1 for v in by_cap.values() if len(v) > 1)
    return {
        "total_records": n,
        "unique_content_groups": len(comp_map),
        "exact_sha256_duplicate_clusters": exact_sha_dups,
        "exact_phash_duplicate_clusters": exact_phash_dups,
        "near_phash_candidate_pairs": len(near_pairs),
        "caption_duplicate_clusters": cap_dups,
    }


def detect_conflicting_identical_inputs(records: list[UnifiedManifestRecord]) -> list[dict[str, Any]]:
    """Identify identical (image_sha256, normalized_caption) pairs carrying conflicting overall labels."""
    buckets: dict[tuple[str, str], list[UnifiedManifestRecord]] = defaultdict(list)
    for rec in records:
        if rec.image_sha256 == UNKNOWN:
            continue
        key = (rec.image_sha256, normalize_caption_for_dedup(rec.caption))
        buckets[key].append(rec)

    conflicts: list[dict[str, Any]] = []
    for (sha, cap_key), items in buckets.items():
        labels = {it.overall_manipulation_label for it in items}
        if len(labels) > 1:
            conflicts.append(
                {
                    "image_sha256": sha,
                    "caption_key": cap_key,
                    "sample_ids": [it.sample_id for it in items],
                    "splits": [it.split for it in items],
                    "labels": [it.overall_manipulation_label for it in items],
                }
            )
    return conflicts


def check_cross_split_leakage(records: list[UnifiedManifestRecord]) -> dict[str, Any]:
    """Audit cross-split overlap across content_group_id, original_image_id, sha256, phash, and captions."""
    split_sets: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for rec in records:
        if rec.split == "unassigned":
            continue
        s = rec.split
        split_sets[s]["content_group_id"].add(rec.content_group_id)
        if rec.original_image_id != UNKNOWN:
            split_sets[s]["original_image_id"].add(rec.original_image_id)
        if rec.image_sha256 != UNKNOWN:
            split_sets[s]["image_sha256"].add(rec.image_sha256)
        if rec.perceptual_hash != UNKNOWN:
            split_sets[s]["perceptual_hash"].add(rec.perceptual_hash)
        ckey = normalize_caption_for_dedup(rec.caption)
        if len(ckey) >= 12:
            split_sets[s]["caption_norm"].add(ckey)

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    keys = ["content_group_id", "original_image_id", "image_sha256", "perceptual_hash", "caption_norm"]
    overlaps: dict[str, dict[str, int]] = {}
    blocking_violations = 0
    for a, b in pairs:
        pair_key = f"{a}_vs_{b}"
        overlaps[pair_key] = {}
        for k in keys:
            inter = split_sets[a][k] & split_sets[b][k]
            overlaps[pair_key][k] = len(inter)
            if len(inter) > 0:
                blocking_violations += len(inter)

    return {
        "overlaps": overlaps,
        "total_cross_split_violations": blocking_violations,
        "leakage_free": blocking_violations == 0,
    }


def assert_zero_leakage(records: list[UnifiedManifestRecord]) -> None:
    """Raise AssertionError if any cross-split content/duplicate leakage exists."""
    report = check_cross_split_leakage(records)
    if not report["leakage_free"]:
        raise AssertionError(f"Cross-split leakage detected: {report['overlaps']}")
