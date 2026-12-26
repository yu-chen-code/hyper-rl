# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Assign leased, whole GRPO groups to DP ranks before transferring CPU payloads."""

from collections import defaultdict, deque
from heapq import heapify, heappop, heappush


def _validate_batch(tokens: list[int], rows: list[int], quota: int, mini: int) -> None:
    """Reject malformed counts before deriving rank or optimizer boundaries."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
           for value in (quota, mini, *tokens, *rows)):
        raise ValueError("Group balancing requires positive integer counts and batch sizes")
    if not tokens or len(tokens) != len(rows) or len(tokens) % quota:
        raise ValueError("Group balancing requires a complete batch with equal rank quotas")
    if any(cost < 2 * count for cost, count in zip(tokens, rows)):
        raise ValueError("Each group must contain complete rows with prompt and action tokens")


def _compatible_slots(rows: list[int], quota: int, mini: int) -> list[list[int]]:
    """Group interchangeable slots without moving any row between optimizer steps."""
    # Variable call counts can be placed freely when even the longest combination
    # fits in one mini-batch. DP call padding is applied later by the trainer.
    if sum(sorted(rows, reverse=True)[:quota]) <= mini:
        return [list(range(len(rows)))]

    # Otherwise keep row counts per slot fixed. Groups spanning a boundary also
    # need the same starting offset to keep each call in its original update.
    slots = defaultdict(list)
    for first in range(0, len(rows), quota):
        start = 0
        for index in range(first, first + quota):
            step, offset = divmod(start, mini)
            boundary = offset if offset + rows[index] > mini else -1
            slots[step, rows[index], boundary].append(index)
            start += rows[index]
    return list(slots.values())


def balanced_group_indices(tokens: list[int], rows: list[int], groups_per_rank: int,
                           mini_batch_size: int) -> tuple[list[int], dict[str, int]]:
    """Plan rank-major placement of one FIFO lease and report unpadded token loads.

    Args:
        tokens: Attended tokens across every call of each complete group.
        rows: Trajectory row count of each group, in the same FIFO order.
        groups_per_rank: Exact group quota on each data-parallel rank.
        mini_batch_size: Local Actor optimizer mini-batch size in rows.

    Returns:
        A permutation of the lease and before/after rank load extrema. Ties
        use FIFO order and DP rank. Keep FIFO if the peak and skew do not improve.
    """
    _validate_batch(tokens, rows, groups_per_rank, mini_batch_size)
    before = [sum(tokens[start:start + groups_per_rank]) for start in range(0, len(tokens), groups_per_rank)]
    loads = [0] * len(before)
    order = list(range(len(tokens)))
    for bucket in _compatible_slots(rows, groups_per_rank, mini_batch_size):
        slots = defaultdict(deque)
        for index in bucket:
            slots[index // groups_per_rank].append(index)
        available = [(loads[rank], rank) for rank in slots]
        heapify(available)
        for index in sorted(bucket, key=tokens.__getitem__, reverse=True):
            _, rank = heappop(available)
            order[slots[rank].popleft()] = index
            loads[rank] += tokens[index]
            if slots[rank]:
                heappush(available, (loads[rank], rank))

    if sorted(loads, reverse=True) >= sorted(before, reverse=True):
        order, loads = list(range(len(tokens))), before
    return order, {
        "async/dp_tokens_max_before": max(before), "async/dp_tokens_min_before": min(before),
        "async/dp_tokens_max_after": max(loads), "async/dp_tokens_min_after": min(loads),
    }
