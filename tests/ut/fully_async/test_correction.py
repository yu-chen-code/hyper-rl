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
"""Disjoint GRPO correction at the actual lease, learner and reporting boundaries."""
from dataclasses import asdict, replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_rl.async_runtime.protocol import AsyncTrainingConfig, ExperienceBuffer
from hyper_rl.config.schema import RolloutCorrectionConfig
from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.trainer.fully_async import FullyAsyncTrainer
from tests.ut.fully_async.support import group as make_group


class TestDisjointCorrection(unittest.TestCase):
    """Exercise real payload decoding and rejection without starting an inference service."""

    def setUp(self) -> None:
        """Hold sampling policy 1 fixed while the learner has already completed three steps."""
        trainer = FullyAsyncTrainer.__new__(FullyAsyncTrainer)
        trainer.settings = AsyncTrainingConfig.from_mapping({
            "balance_group_tokens": True,
            "off_policy": {"mode": "decoupled", "rejection": "group", "max_abs_log_ratio": 1.,
                           "max_refill_rounds": 1},
        })
        trainer.config = {"train": {"response_mini_batch_size": 4}}
        trainer.state = SimpleNamespace(global_step=3, consumed_samples=0, consumed_tokens=0)
        trainer.optimizer_steps, trainer.source_update, trainer.version = 3, 0, 1
        trainer.parallel_dims = SimpleNamespace(dp_size=1, dp_rank=0)
        trainer.device, trainer.loss_audit, trainer._dp_group_info = "cpu", None, None
        trainer.sampler, trainer.publication, trainer.trace, trainer.tracker = Mock(), Mock(), Mock(), Mock()
        trainer.run_synchronized = lambda _, call: call()
        settings = GenerationSettings(8, 1., 1., 0, True, 0, 2, collect_log_probs=True)
        trainer.rollout_manager = SimpleNamespace(agent_runner=SimpleNamespace(settings=settings))
        trainer.targets = SimpleNamespace(prepare=lambda batch, *_: (batch, {}))
        trainer.actor = Mock()
        trainer.actor.update.return_value = SimpleNamespace(optimizer_steps=1, gradient_norm=1., valid_tokens=8)
        trainer.buffer = ExperienceBuffer(trainer.settings.sampling_config(), 2)
        for _ in range(3):
            trainer.buffer.accept(make_group(trainer.buffer.reserve(1, 0)).encode(2, 65536))
        self.trainer = trainer
        report = patch("hyper_rl.trainer.fully_async.report_async_update")
        self.report = report.start()
        self.addCleanup(report.stop)
        record = patch("hyper_rl.trainer.fully_async.record_async_rollout")
        record.start()
        self.addCleanup(record.stop)

    def test_only_accepted_groups_reach_the_current_learner_anchor(self) -> None:
        """Reject one outlying token's whole group and refill without publishing."""
        trainer = self.trainer
        self.assertNotIn("off_policy", asdict(trainer.buffer.settings))
        behavior = torch.tensor([[-.7, -.8]] * 4)
        first_anchor = behavior.clone()
        first_anchor[0, 1] -= 2.
        anchor = (behavior - .1).requires_grad_()
        trainer.actor.compute_log_probs.side_effect = [first_anchor, anchor]
        trainer._train_one_update()
        self.assertEqual(trainer.actor.compute_log_probs.call_count, 2)
        trainer.actor.update.assert_called_once()
        accepted = trainer.actor.update.call_args.args[0]
        self.assertEqual([row.group_id for row in accepted.trajectories], ["1", "1", "2", "2"])
        self.assertEqual(accepted.metadata["off_policy_anchor_version"], 4)
        self.assertFalse(accepted.old_log_probs.requires_grad)
        torch.testing.assert_close(accepted.old_log_probs, anchor)
        torch.testing.assert_close(accepted.rollout_log_probs, behavior)
        torch.testing.assert_close(accepted.rollout_is_weights, (anchor - behavior).exp())
        self.assertEqual((trainer.state.global_step, trainer.optimizer_steps, trainer.version), (4, 4, 1))
        self.assertEqual((trainer.state.consumed_samples, trainer.state.consumed_tokens), (4, 8))
        self.assertEqual((trainer.buffer.dropped_groups, trainer.buffer.consumed_groups), (1, 2))
        trainer.publication.publish.assert_not_called()
        self.report.assert_called_once()
        self.assertEqual(self.report.call_args.args[-1]["off_policy/refill_rounds"], 1)

    def test_exhaustion_never_commits_or_advances_the_learner(self) -> None:
        """Both attempts reject the first group, leaving the remaining FIFO group available."""
        trainer = self.trainer
        anchor = torch.tensor([[-.7, -.8]] * 4)
        anchor[0, 0] -= 2.
        trainer.actor.compute_log_probs.return_value = anchor
        with self.assertRaisesRegex(RuntimeError, "max_refill_rounds"):
            trainer._train_one_update()
        self.assertEqual(trainer.actor.compute_log_probs.call_count, 2)
        trainer.actor.update.assert_not_called()
        trainer.publication.publish.assert_not_called()
        self.report.assert_not_called()
        self.assertEqual((trainer.state.global_step, trainer.optimizer_steps, trainer.version), (3, 3, 1))
        self.assertEqual((trainer.state.consumed_samples, trainer.state.consumed_tokens), (0, 0))
        self.assertEqual((trainer.buffer.dropped_groups, trainer.buffer.consumed_groups), (2, 0))
        self.assertEqual(tuple(trainer.buffer.ready), (2,))
        self.assertEqual(trainer.buffer.selected, ())

    def test_invalid_anchor_is_an_error_without_a_rejection_or_commit(self) -> None:
        """Never turn invalid scores into replaceable samples."""
        trainer = self.trainer
        trainer.actor.compute_log_probs.return_value = torch.full((4, 2), float("nan"))
        with self.assertRaisesRegex(ValueError, "finite"):
            trainer._train_one_update()
        trainer.actor.update.assert_not_called()
        self.assertEqual(trainer.buffer.selected, (0, 1))
        self.assertEqual((trainer.buffer.dropped_groups, trainer.buffer.consumed_groups), (0, 0))

    def test_actor_failure_preserves_the_uncommitted_lease(self) -> None:
        """A validated anchor does not transfer ownership until optimization succeeds."""
        trainer = self.trainer
        trainer.actor.compute_log_probs.return_value = torch.tensor([[-.7, -.8]] * 4)
        trainer.actor.update.side_effect = RuntimeError("optimizer failed")
        with self.assertRaisesRegex(RuntimeError, "optimizer failed"):
            trainer._train_one_update()
        self.assertEqual(trainer.buffer.selected, (0, 1))
        self.assertEqual((trainer.buffer.dropped_groups, trainer.buffer.consumed_groups), (0, 0))
        self.assertEqual((trainer.state.global_step, trainer.optimizer_steps), (3, 3))
        self.report.assert_not_called()
        trainer.publication.publish.assert_not_called()

    def test_remote_rejection_aborts_all_ranks_before_actor_update(self) -> None:
        """A clean local shard must still respect another rank's rejection decision."""
        trainer = self.trainer
        trainer.settings = replace(trainer.settings, groups_per_dp_rank=1)
        trainer.buffer.settings = trainer.settings.sampling_config()
        trainer.parallel_dims = SimpleNamespace(dp_size=2, dp_rank=0, dp_cp_mesh=Mock())
        trainer.actor.compute_log_probs.return_value = torch.tensor([[-.7, -.8]] * 2)
        _, payloads = trainer._root_command()

        def gather(results: list, local: tuple, *, group: object) -> None:
            self.assertIs(group, trainer.parallel_dims.dp_cp_mesh.get_group.return_value)
            self.assertEqual(local, ())
            results[1] = ("1",)

        with patch("hyper_rl.async_runtime.correction.correction_metrics", return_value={}), patch(
                "hyper_rl.async_runtime.correction.dist.all_gather_object", side_effect=gather):
            self.assertFalse(trainer._update(payloads))
        trainer.actor.update.assert_not_called()
        self.assertEqual(trainer.buffer.selected, ())
        self.assertEqual(tuple(trainer.buffer.ready), (0, 2))
        self.assertEqual(trainer.buffer.dropped_groups, 1)

    def test_metrics_only_keeps_behavior_as_the_loss_anchor(self) -> None:
        """Correction statistics must not silently opt into importance weighting."""
        trainer = self.trainer
        trainer.settings = replace(trainer.settings, off_policy=RolloutCorrectionConfig(mode="metrics_only"))
        trainer.actor.compute_log_probs.return_value = torch.full((4, 2), -2.)
        trainer._train_one_update()
        accepted = trainer.actor.update.call_args.args[0]
        torch.testing.assert_close(accepted.old_log_probs, accepted.rollout_log_probs)
        self.assertIsNone(accepted.rollout_is_weights)
        self.assertEqual(self.report.call_args.args[-1]["off_policy/action_tokens"], 8)

    def test_disabled_correction_never_requests_an_anchor(self) -> None:
        """The default path keeps its original Actor call count and loss fields."""
        trainer = self.trainer
        trainer.settings = replace(trainer.settings, off_policy=RolloutCorrectionConfig())
        trainer._train_one_update()
        trainer.actor.compute_log_probs.assert_not_called()
        accepted = trainer.actor.update.call_args.args[0]
        self.assertNotIn("off_policy_anchor_version", accepted.metadata)
        self.assertEqual(self.report.call_args.args[-1], {})
