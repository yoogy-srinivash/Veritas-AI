"""Group-aware stratified sampling and train-only class-weight computation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from src.data.dedup import normalize_caption_for_dedup
from src.data.schema import SUPPORTED_DGM4_CATEGORIES


def _pick_unique_group_samples(
    items: list[dict[str, Any]],
    target_n: int,
    rng: np.random.Generator,
    used_ids: set[str],
    used_caps: set[str],
) -> list[dict[str, Any]]:
    """Sample up to ``target_n`` items prioritizing unused original IDs and captions."""
    candidates = [
        it for it in items
        if str(it["id"]) not in used_ids and normalize_caption_for_dedup(it.get("text")) not in used_caps
    ]
    if len(candidates) <= target_n:
        chosen = candidates
    else:
        idxs = rng.choice(len(candidates), size=target_n, replace=False)
        chosen = [candidates[int(i)] for i in sorted(idxs)]

    for it in chosen:
        used_ids.add(str(it["id"]))
        ckey = normalize_caption_for_dedup(it.get("text"))
        if len(ckey) >= 12:
            used_caps.add(ckey)
    return chosen


def select_dgm4_subset(
    raw_splits: dict[str, list[dict[str, Any]]],
    total_target: int = 15000,
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Select a group-diverse, leakage-protected ~15k DGM4 subset preserving official splits.

    - Protects official ``val`` and ``test`` splits by removing any ``train`` items
      whose ``id`` or normalized caption overlaps ``val`` or ``test``.
    - Balances ``train`` (~50% ``orig``, ~50% manipulated distributed across all 8
      manipulation categories while respecting unique-group diversity).
    - Preserves official ``val`` and ``test`` category prevalences via stratified
      group-aware sampling (no artificial balancing of evaluation splits).
    """
    rng = np.random.default_rng(seed)

    val_items = raw_splits["val"]
    test_items = raw_splits["test"]
    train_items = raw_splits["train"]

    eval_ids = {str(it["id"]) for it in val_items} | {str(it["id"]) for it in test_items}
    eval_caps = {
        normalize_caption_for_dedup(it.get("text"))
        for it in (val_items + test_items)
        if len(normalize_caption_for_dedup(it.get("text"))) >= 12
    }

    # Also enforce disjoint IDs between val and test if raw DGM4 shares any
    val_ids = {str(it["id"]) for it in val_items}
    val_caps = {
        normalize_caption_for_dedup(it.get("text"))
        for it in val_items
        if len(normalize_caption_for_dedup(it.get("text"))) >= 12
    }

    filtered_test = [
        it for it in test_items
        if str(it["id"]) not in val_ids and normalize_caption_for_dedup(it.get("text")) not in val_caps
    ]
    filtered_train = [
        it for it in train_items
        if str(it["id"]) not in eval_ids and normalize_caption_for_dedup(it.get("text")) not in eval_caps
    ]

    n_train_target = int(round(total_target * split_ratios[0]))
    n_val_target = int(round(total_target * split_ratios[1]))
    n_test_target = total_target - n_train_target - n_val_target

    # --- 1. Stratified natural-prevalence sampling for val & test ---
    def sample_eval_split(items: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            cat = it.get("fake_cls")
            if cat in SUPPORTED_DGM4_CATEGORIES:
                by_cat[cat].append(it)
        total_avail = sum(len(v) for v in by_cat.values())
        used_ids: set[str] = set()
        used_caps: set[str] = set()
        selected: list[dict[str, Any]] = []

        # Guarantee minority representation while keeping proportional official prevalence
        allocations: dict[str, int] = {}
        for cat in SUPPORTED_DGM4_CATEGORIES:
            avail = len(by_cat[cat])
            if avail == 0:
                allocations[cat] = 0
                continue
            prop = int(round(target * (avail / total_avail)))
            allocations[cat] = max(min(avail, 15), prop)

        # Adjust allocations gently to hit exact target
        diff = sum(allocations.values()) - target
        if diff != 0:
            # Adjust largest categories first
            for cat in sorted(SUPPORTED_DGM4_CATEGORIES, key=lambda c: allocations[c], reverse=True):
                if diff == 0:
                    break
                if diff > 0 and allocations[cat] > 20:
                    take = min(diff, allocations[cat] - 20)
                    allocations[cat] -= take
                    diff -= take
                elif diff < 0 and allocations[cat] < len(by_cat[cat]):
                    add = min(-diff, len(by_cat[cat]) - allocations[cat])
                    allocations[cat] += add
                    diff += add

        for cat in SUPPORTED_DGM4_CATEGORIES:
            picked = _pick_unique_group_samples(by_cat[cat], allocations[cat], rng, used_ids, used_caps)
            selected.extend(picked)
        return selected

    sel_val = sample_eval_split(val_items, n_val_target)
    sel_test = sample_eval_split(filtered_test, n_test_target)

    # --- 2. Balanced group-diverse sampling for train ---
    train_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in filtered_train:
        cat = it.get("fake_cls")
        if cat in SUPPORTED_DGM4_CATEGORIES:
            train_by_cat[cat].append(it)

    used_train_ids: set[str] = set()
    used_train_caps: set[str] = set()

    orig_target = n_train_target // 2
    manip_target = n_train_target - orig_target
    manip_cats = [c for c in SUPPORTED_DGM4_CATEGORIES if c != "orig"]

    sel_train_orig = _pick_unique_group_samples(
        train_by_cat["orig"], orig_target, rng, used_train_ids, used_train_caps
    )

    # Water-filling allocation across the 8 manipulation categories to maximize minority representation
    # without forcing quotas beyond unique-group availability
    per_cat_quota = {c: 0 for c in manip_cats}
    remaining = manip_target
    avail_counts = {c: len(train_by_cat[c]) for c in manip_cats}
    active = [c for c in manip_cats if avail_counts[c] > 0]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active = []
        for c in active:
            cap = avail_counts[c] - per_cat_quota[c]
            give = min(share, cap, remaining)
            per_cat_quota[c] += give
            remaining -= give
            if per_cat_quota[c] < avail_counts[c]:
                next_active.append(c)
        active = next_active

    sel_train_manip: list[dict[str, Any]] = []
    # Sample rarest manipulation categories first so they get first pick of unique original IDs
    for c in sorted(manip_cats, key=lambda k: len(train_by_cat[k])):
        picked = _pick_unique_group_samples(
            train_by_cat[c], per_cat_quota[c], rng, used_train_ids, used_train_caps
        )
        sel_train_manip.extend(picked)

    # Backfill if unique-ID dedup left minor shortfall
    shortfall = manip_target - len(sel_train_manip)
    if shortfall > 0:
        for c in sorted(manip_cats, key=lambda k: len(train_by_cat[k]), reverse=True):
            if shortfall <= 0:
                break
            extra = _pick_unique_group_samples(
                train_by_cat[c], shortfall, rng, used_train_ids, used_train_caps
            )
            sel_train_manip.extend(extra)
            shortfall -= len(extra)

    sel_train = sel_train_orig + sel_train_manip
    rng.shuffle(sel_train)

    audit = {
        "raw_counts": {k: len(v) for k, v in raw_splits.items()},
        "filtered_train_after_eval_protection": len(filtered_train),
        "filtered_test_after_val_protection": len(filtered_test),
        "selected_counts": {"train": len(sel_train), "val": len(sel_val), "test": len(sel_test)},
        "train_category_counts": dict(Counter(it["fake_cls"] for it in sel_train)),
        "val_category_counts": dict(Counter(it["fake_cls"] for it in sel_val)),
        "test_category_counts": dict(Counter(it["fake_cls"] for it in sel_test)),
    }
    return {"train": sel_train, "val": sel_val, "test": sel_test}, audit


def compute_train_class_weights(train_labels: list[int]) -> dict[str, float]:
    """Compute balanced class weights strictly from training split labels."""
    arr = np.asarray(train_labels, dtype=np.int64)
    classes = np.array([0, 1], dtype=np.int64)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=arr)
    return {"0": round(float(weights[0]), 6), "1": round(float(weights[1]), 6)}
