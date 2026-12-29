"""Leakage-free stratified train/val/test splitting grouped by primary disease."""

from __future__ import annotations

import random
from collections import defaultdict

from neuromind.schemas import DocumentRecord


def stratified_split(
    docs: list[DocumentRecord],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[DocumentRecord], list[DocumentRecord], list[DocumentRecord]]:
    """Split documents by primary disease label so every disease appears in train/val/test."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    rng = random.Random(seed)
    buckets: dict[str, list[DocumentRecord]] = defaultdict(list)
    for doc in docs:
        primary = doc.diseases[0] if doc.diseases else "untagged"
        buckets[primary].append(doc)

    train: list[DocumentRecord] = []
    val: list[DocumentRecord] = []
    test: list[DocumentRecord] = []

    for _, items in sorted(buckets.items()):
        items_copy = list(items)
        rng.shuffle(items_copy)
        n = len(items_copy)
        if n == 1:
            items_copy[0].split = "train"
            train.append(items_copy[0])
            continue
        if n == 2:
            items_copy[0].split = "train"
            items_copy[1].split = "val"
            train.append(items_copy[0])
            val.append(items_copy[1])
            continue

        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_val = 1
            n_train = max(1, n - 2)

        for d in items_copy[:n_train]:
            d.split = "train"
            train.append(d)
        for d in items_copy[n_train : n_train + n_val]:
            d.split = "val"
            val.append(d)
        for d in items_copy[n_train + n_val :]:
            d.split = "test"
            test.append(d)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test
