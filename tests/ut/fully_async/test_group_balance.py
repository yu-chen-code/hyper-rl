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
"""CPU-only tests of complete-group scheduling across DP and optimizer boundaries."""
import unittest

from hyper_rl.async_runtime.group_balance import balanced_group_indices


class TestGroupBalance(unittest.TestCase):
    """Keep each optimizer step's global set of training calls unchanged."""

    def test_skewed_groups_with_multiple_calls_and_different_lengths(self) -> None:
        """All calls contribute to the cost. Each rank receives exactly two groups."""
        order, metrics = balanced_group_indices([24, 20, 8, 6], [4, 3, 2, 2], 2, 7)
        self.assertEqual(order, [0, 3, 1, 2])
        self.assertEqual(metrics, {
            "async/dp_tokens_max_before": 44, "async/dp_tokens_min_before": 14,
            "async/dp_tokens_max_after": 30, "async/dp_tokens_min_after": 28,
        })

    def test_preserve_optimizer_membership_even_if_a_group_spans_steps(self) -> None:
        """Exercise both crossing and non-crossing slots, including unequal call counts."""
        tokens, rows, quota = [40, 30, 21, 12, 8, 9, 7, 6, 11], [3, 3, 2, 3, 3, 2, 2, 2, 4], 3
        for mini in (1, 2, 3, 4, 6, 8, 12):
            with self.subTest(mini=mini):
                order, metrics = balanced_group_indices(tokens, rows, quota, mini)
                self.assertEqual(sorted(order), list(range(len(tokens))))
                self.assertLessEqual(metrics["async/dp_tokens_max_after"], metrics["async/dp_tokens_max_before"])
                for start in range(0, len(tokens), quota):
                    cursor = 0
                    for index in order[start:start + quota]:
                        original = sum(rows[index // quota * quota:index])
                        for call in range(rows[index]):
                            self.assertEqual((cursor + call) // mini, (original + call) // mini)
                        cursor += rows[index]

    def test_tie_breaks_and_no_improvement_keep_fifo(self) -> None:
        """Equal-cost and single-rank dispatches do not churn group identities."""
        for costs, quota in (([8] * 6, 2), ([20, 8, 8, 20], 2), ([18, 6, 12], 3), ([14, 8], 1)):
            with self.subTest(costs=costs, quota=quota):
                order, _ = balanced_group_indices(costs, [2] * len(costs), quota, 8)
                self.assertEqual(order, list(range(len(costs))))
        self.assertEqual(balanced_group_indices([20, 20, 6, 6], [2] * 4, 2, 4)[0], [0, 2, 1, 3])

    def test_invalid_costs_or_incomplete_quota_are_rejected(self) -> None:
        """Reject empty, partial or malformed plans before leasing anything."""
        for inputs in (([], [], 1, 4), ([6], [2, 2], 1, 4), ([6], [2], 2, 4), ([3], [2], 1, 4),
                       ([6], [True], 1, 4), ([6.5], [2], 1, 4), ([6], [2], True, 4), ([6], [2], 1, 0)):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                balanced_group_indices(*inputs)
