"""Writer-independent train / validation / test assignment.

A writer is placed in exactly one split. Samples from that writer stay with
the writer, including a dataset's skilled-forgery class when one exists.
The seed makes the assignment repeatable.
"""

from __future__ import annotations

import random


def assign_splits(writer_ids, seed: int = 2026) -> dict[str, str]:
    writers = sorted(set(writer_ids))
    if not writers:
        return {}
    order = writers[:]
    random.Random(seed).shuffle(order)
    n = len(order)
    if n == 1:
        return {order[0]: "train"}
    if n == 2:
        return {order[0]: "train", order[1]: "test"}
    n_test = max(1, int(round(n * 0.15)))
    n_val = max(1, int(round(n * 0.15)))
    while n_test + n_val >= n and (n_test > 1 or n_val > 1):
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1 if n >= 3 else 0
        if n_test + n_val >= n:
            n_val = 0
    mapping = {}
    for writer in order[:n_test]:
        mapping[writer] = "test"
    for writer in order[n_test:n_test + n_val]:
        mapping[writer] = "validation"
    for writer in order[n_test + n_val:]:
        mapping[writer] = "train"
    return mapping
