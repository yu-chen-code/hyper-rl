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
"""Integration tests of whole-group scheduling in the colocated training loop."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from hyper_rl.async_runtime.colocated import ColocateAsyncRollouter
from tests.ut.colocate_async.support import trainer_fixture
from tests.ut.fully_async.support import group_with_length


class TestColocateGroupBalance(unittest.TestCase):
    """Reject transitions that can race generation, training or publication."""

    def setUp(self) -> None:
        """Install CPU fixtures and register cleanup for each isolated case."""
        self.coordinator = patch("hyper_rl.trainer.colocate_async.coordinator_call",
                                 side_effect=lambda _, callback: callback())
        self.coordinator.start()
        self.addCleanup(self.coordinator.stop)

    def test_balanced_lease_rejects_by_identity_then_refills_in_fifo_order(self) -> None:
        """A rejected group releases credits while the other groups retain their order."""
        trainer, events, _ = trainer_fixture()
        trainer.settings = replace(trainer.settings, groups_per_dp_rank=2, balance_group_tokens=True)
        trainer.sampling, trainer.batch_size = trainer.settings.sampling_config(2), 4
        trainer.config["train"]["response_mini_batch_size"] = 4
        trainer.config["rollout"] = {"num_return_sequences": 2}
        with patch("hyper_rl.async_runtime.colocated.AsyncRuntime"):
            trainer.rollouter = ColocateAsyncRollouter(trainer.config, trainer.sampling)
        buffer = trainer.rollouter.buffer
        for length in (12, 10, 4, 3, 6):
            task = buffer.reserve(1, 0)
            buffer.accept(group_with_length(task, length).encode(2, 65536))
        payloads = trainer.rollouter.sample_batch(1, 0, 4)
        self.assertEqual(payloads, tuple(buffer.ready[key] for key in (0, 3, 1, 2)))
        self.assertEqual(trainer.rollouter.metrics()["async/dp_tokens_max_after"], 30)
        trainer._correct_experience = lambda batch: (batch, {}, ("3",))
        rejected = trainer._update_actor(payloads)
        self.assertEqual(rejected.rejected_groups, ("3",))
        self.assertEqual(tuple(buffer.ready), (0, 1, 2, 4))
        self.assertEqual((buffer.selected, buffer.consumed_groups, buffer.dropped_groups), ((), 0, 1))
        self.assertNotIn("async/dp_tokens_max_after", trainer.rollouter.metrics())
        self.assertEqual(trainer.version, 1)
        self.assertNotIn("update_start", events)
        del trainer._correct_experience
        payloads = trainer.rollouter.sample_batch(1, 0, 4)
        self.assertEqual(buffer.selected, (0, 1, 2, 4))
        result = trainer._update_actor(payloads)
        self.assertEqual([row.group_id for row in result.rollout.trajectories], ["0", "0", "2", "2"])
        self.assertEqual((buffer.consumed_groups, buffer.dropped_groups), (4, 1))
        self.assertEqual(trainer.rollouter.metrics()["async/dp_tokens_max_after"], 32)
        self.assertEqual(trainer.version, 2)
        self.assertFalse(buffer.ready)
