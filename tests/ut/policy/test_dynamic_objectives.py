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
"""CPU objective parity across variable-length Actor, anchor and Reference calls."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn.utils import parameters_to_vector

from hyper_rl.algorithm import build_algorithm
from hyper_rl.algorithm.distillation import compose_training_algorithm, compute_opd_loss
from hyper_rl.config.validate import _validate_dynamic_batching
from hyper_rl.data.contracts import ExperienceBatch, Trajectory
from hyper_rl.data.experience import ExperiencePreparer
from hyper_rl.distillation.config import parse_distillation_config
from hyper_rl.distillation.monitoring import validate_probability_gate
from hyper_rl.workers.actor import Actor
from hyper_rl.workers.input.batching import select_experience_rows
from hyper_rl.workers.targets import TargetPreparer
from tests.ut.policy.test_dynamic_batch import CausalLogitsPolicy, TokenPolicy, make_experience


def _recipe(name: str, teachers: int) -> dict:
    """Build the task recipe before pure distillation replaces its role requirements."""
    return {
        "algorithm": {
            "name": "gspo" if name == "gspo" else "grpo",
            "loss_aggregation": "seq-mean-token-mean" if name == "gspo" else "token-mean",
            "kl_coef": 0.01,
        },
        "distillation": {
            "enabled": bool(teachers),
            "teachers": {
                str(index): {"model_path": "/teacher", "endpoint": "http://localhost:9000", "max_model_len": 32}
                for index in range(teachers)
            },
            "loss": {"use_task_rewards": name != "opd", "coefficient": 0.7},
        },
        "train": {
            "accelerator": {"tp": 1}, "balance_dp_tokens": True, "max_tokens_per_micro_batch": 12,
            "old_log_prob_max_tokens_per_micro_batch": 14, "reference_log_prob_max_tokens_per_micro_batch": 16,
        },
    }


def _rollout(actor: Actor, teachers: int) -> ExperienceBatch:
    """Use two reward groups, a masked observation and a sampled policy distinct from the Actor."""
    batch = make_experience([4, 9, 5, 7])
    actions = batch.action_mask.clone()
    actions[1, 3:5] = False
    sampled = actor.compute_log_probs(batch) - 0.02
    rows = tuple(
        Trajectory(
            trajectory_id=str(index), prompt_id=str(index // 2), group_id=str(index // 2),
            policy_version=2, worker_policy_version=2, turns=(), token_ids=row.token_ids,
            attention_mask=batch.attention_mask[index, :row.token_ids.numel()],
            action_mask=actions[index, :row.token_ids.numel()],
            rollout_log_probs=sampled[index, :row.token_ids.numel() - 1],
            reward=float(batch.rewards[index]), reward_components={}, done=True, truncated=False,
            terminal_reason="stop",
        )
        for index, row in enumerate(batch.trajectories)
    )
    teacher = sampled - torch.tensor([0.3, -0.1, 0.2, -0.3])[:, None] if teachers else None
    return replace(
        batch, trajectories=rows, worker_policy_version=2, action_mask=actions,
        rollout_log_probs=sampled, old_log_probs=sampled, advantages=None, reference_log_probs=None,
        teacher_log_probs=teacher,
        teacher_keys=tuple(str(index % teachers) for index in range(4)) if teachers else None,
    )


def _roles(config: dict, model: torch.nn.Module, gradients: list[torch.Tensor], dynamic: bool) -> TargetPreparer:
    """Use the same optimizer, loss and target pipeline in both schedules."""
    teacher = parse_distillation_config(config["distillation"])
    algorithm = compose_training_algorithm(build_algorithm(config["algorithm"]), teacher)
    train = config["train"] if dynamic else {}
    if dynamic:
        _validate_dynamic_batching(config, SimpleNamespace(family="qwen3"), algorithm)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False)

    def record_gradient(*_args: object) -> None:
        gradients.append(parameters_to_vector(parameter.grad for parameter in model.parameters()).detach().clone())

    optimizer.register_step_pre_hook(record_gradient)
    actor = Actor(
        model, algorithm, 2, optimizer=optimizer, device=torch.device("cpu"), response_mini_batch_size=4,
        max_grad_norm=0, distillation=teacher if teacher.enabled else None, balance_dp_tokens=dynamic,
        max_tokens_per_micro_batch=train.get("max_tokens_per_micro_batch"),
        log_prob_max_tokens_per_micro_batch=train.get("old_log_prob_max_tokens_per_micro_batch"),
    )
    reference = None
    if algorithm.requirements.roles.reference:
        reference = Actor(
            deepcopy(model), algorithm, 2,
            log_prob_max_tokens_per_micro_batch=train.get("reference_log_prob_max_tokens_per_micro_batch"),
        )
    return TargetPreparer(
        actor=actor, reference_actor=reference, critic=None, algorithm=algorithm,
        experience_preparer=ExperiencePreparer(algorithm, SimpleNamespace(rank_size=1)),
        run_synchronized=lambda _label, operation: operation(), balance_dp_tokens=dynamic,
        old_log_prob_source="actor" if not teacher.enabled else "rollout", has_teacher=teacher.enabled,
    )


def _train_step(roles: TargetPreparer, rollout: ExperienceBatch) -> tuple:
    """Run real anchor, Reference, teacher gate, objective and metric code."""
    batch, _ = roles.prepare(rollout, True, {})
    if roles.has_teacher:
        validate_probability_gate(batch, roles.actor.distillation, group=None, size=1)
    metrics = roles.actor.update(batch)
    weights = parameters_to_vector(roles.actor.parameters()).detach()
    return metrics, batch, weights, roles.actor.distillation_metrics()


def _check_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    return float((actual - expected).abs().max())


class TestDynamicObjectives(TestCase):
    """Exercise real FP32 updates with distinct teacher signals and nonuniform row lengths."""

    def compare_updates(self, name: str, teachers: int) -> list[dict]:
        """Compare every optimizer step, including full gradients before SGD clears them."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = CausalLogitsPolicy()
        config = _recipe(name, teachers)
        gradients = [[], []]
        fixed = _roles(config, model, gradients[0], False)
        dynamic = _roles(config, deepcopy(model), gradients[1], True)
        records = []
        with patch("hyper_rl.utils.monitoring.metrics.dist.get_rank", return_value=0), patch(
            "hyper_rl.workers.engine.optimizer.hsdp_sync_stream",
        ), patch("hyper_rl.workers.engine.optimizer.clip_grad_norm_", torch.nn.utils.clip_grad_norm_):
            for step in range(10):
                rollout = _rollout(fixed.actor, teachers)
                baseline, original, expected, teacher_metrics = _train_step(fixed, rollout)
                result, reordered, actual, diagnostics = _train_step(dynamic, rollout)
                mask = rollout.loss_action_mask
                self.assertEqual(result.optimizer_steps, 1)
                self.assertEqual(result.micro_batches, 3)
                self.assertEqual(result.valid_tokens, int(mask.sum()))
                self.assertEqual(result.valid_sequences, 4 if name == "gspo" else None)
                _check_error(reordered.old_log_probs[mask], original.old_log_probs[mask])
                if fixed.reference_actor is not None:
                    _check_error(reordered.reference_log_probs[mask], original.reference_log_probs[mask])
                if teachers:
                    self.assertEqual(diagnostics.keys(), teacher_metrics.keys())
                    for key, value in diagnostics.items():
                        _check_error(torch.tensor(value), torch.tensor(teacher_metrics[key]))
                    for route in range(teachers):
                        tokens = diagnostics[f"distillation/teacher/{route}/supervised_tokens"]
                        self.assertEqual(tokens, int(mask[route::teachers].sum()))
                    torch.testing.assert_close(reordered.rollout_log_probs, rollout.rollout_log_probs)
                    self.assertFalse(torch.equal(reordered.old_log_probs[mask], reordered.rollout_log_probs[mask]))
                self.assertEqual([len(values) for values in gradients], [step + 1, step + 1])
                self.assertGreater(result.gradient_norm, 0)
                records.append({
                    "step": step + 1, "fixed_loss": baseline.total_loss, "dynamic_loss": result.total_loss,
                    "loss_error": _check_error(torch.tensor(result.total_loss), torch.tensor(baseline.total_loss)),
                    "gradient_max_error": _check_error(gradients[1][-1], gradients[0][-1]),
                    "parameter_max_error": _check_error(actual, expected),
                })
        return records

    def test_ten_updates_match_across_schedules(self) -> None:
        """The fixed and dynamic policies must follow the same trajectory for ten consecutive steps."""
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        for name, teachers in (("gspo", 0), ("gspo", 1), ("gspo", 2), ("grpo", 1), ("grpo", 2),
                               ("opd", 1), ("opd", 2)):
            with self.subTest(name=name, teachers=teachers):
                self.assertEqual(len(self.compare_updates(name, teachers)), 10)

    def test_incompatible_dynamic_objectives_fail_before_execution(self) -> None:
        """All three budgets reject unsafe combinations even if only inference is dynamic."""
        model = SimpleNamespace(family="qwen3")
        for field in ("max_tokens_per_micro_batch", "old_log_prob_max_tokens_per_micro_batch",
                      "reference_log_prob_max_tokens_per_micro_batch"):
            for name, teachers in (("ppo", 0), ("ppo", 1), ("opd", 0)):
                with self.subTest(name=name, teachers=teachers, field=field):
                    config = _recipe(name, teachers)
                    config["train"] = {"accelerator": {"tp": 1}, field: 12}
                    with self.assertRaisesRegex(ValueError, "Dynamic Actor batching"):
                        _validate_dynamic_batching(config, model, SimpleNamespace(name=name))
        config = _recipe("gspo", 0)
        for key in ("consistency", "async_training", "colocate_async"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "synchronous"):
                _validate_dynamic_batching({**config, key: {}}, model, SimpleNamespace(name="gspo"))

    def test_invalid_teacher_route_stops_the_update(self) -> None:
        """A stale route must not silently disappear from teacher-specific statistics."""
        roles = _roles(_recipe("grpo", 2), TokenPolicy(), [], True)
        invalid = replace(_rollout(roles.actor, 2), teacher_keys=("0", "1", "stale", "0"))
        with self.assertRaisesRegex(ValueError, "unknown teacher"):
            roles.actor.update(invalid)

    def test_balance_keeps_complete_group_targets_and_both_probability_sources(self) -> None:
        """An incoming shard with one row per group cannot reconstruct the original advantages."""
        for name in ("gspo", "grpo", "opd"):
            with self.subTest(name=name):
                roles = _roles(_recipe(name, 2), TokenPolicy(), [], True)
                rollout = _rollout(roles.actor, 2)
                expected = roles.experience_preparer.prepare_targets(rollout)
                indices = [3, 0]
                with patch.object(roles.actor, "balance_rollout",
                                  side_effect=lambda batch: select_experience_rows(batch, indices)), patch(
                    "hyper_rl.utils.monitoring.metrics.dist.get_rank", return_value=0,
                ):
                    batch, diagnostics = roles.prepare(rollout, True, {})
                self.assertEqual(batch.teacher_keys, ("1", "0"))
                self.assertEqual(batch.responses, ("3", "0"))
                self.assertEqual(batch.worker_policy_version, 2)
                self.assertEqual(diagnostics["training/rollout_probs_diff_valid"], 1.0)
                torch.testing.assert_close(batch.advantages, expected.advantages[indices])
                torch.testing.assert_close(batch.rollout_log_probs, rollout.rollout_log_probs[indices])
                torch.testing.assert_close(batch.teacher_log_probs, rollout.teacher_log_probs[indices])
                mask = batch.loss_action_mask
                torch.testing.assert_close(batch.old_log_probs[mask], batch.rollout_log_probs[mask] + 0.02)
                if roles.reference_actor is not None:
                    torch.testing.assert_close(batch.reference_log_probs[mask], batch.old_log_probs[mask])
                self.assertIsNone(rollout.advantages)

    def test_padding_is_excluded_from_both_gspo_and_teacher_denominators(self) -> None:
        """Compare against whole-batch loss sums with different token and sequence denominators."""
        roles = _roles(_recipe("gspo", 2), TokenPolicy(), [], True)
        batch = roles.experience_preparer.prepare_targets(_rollout(roles.actor, 2))
        actions = batch.action_mask.clone()
        actions[1] = False
        mask = actions[:, 1:]
        current = roles.actor.compute_log_probs(batch)
        padding = replace(batch.trajectories[1], action_mask=actions[1], reward=0.0, metadata={"dp_padding": True})
        batch = replace(
            batch, action_mask=actions, teacher_keys=("0", "", "0", "1"),
            trajectories=(batch.trajectories[0], padding, *batch.trajectories[2:]),
            teacher_log_probs=batch.teacher_log_probs.masked_fill(~mask, float("nan")),
            old_log_probs=current, reference_log_probs=current,
            rewards=torch.tensor([0.0, 0.0, 2.0, 3.0]),
        )
        task = roles.algorithm.compute_actor_loss(current, batch.rollout_log_probs, current, batch.advantages, mask)
        teacher = compute_opd_loss(current, batch.rollout_log_probs, batch.teacher_log_probs,
                                   mask, roles.actor.distillation)
        expected = task.total_loss_sum / 3 + roles.actor.distillation.coefficient * teacher / mask.sum()
        with patch("hyper_rl.workers.engine.optimizer.hsdp_sync_stream"), patch(
            "hyper_rl.workers.engine.optimizer.clip_grad_norm_", torch.nn.utils.clip_grad_norm_,
        ):
            result = roles.actor.update(batch)
        self.assertEqual(result.valid_sequences, 3)
        self.assertEqual(result.valid_tokens, int(mask.sum()))
        _check_error(torch.tensor(result.total_loss), expected)
        metrics = roles.actor.distillation_metrics()
        self.assertEqual(metrics["distillation/teacher/1/supervised_tokens"], int(mask[3].sum()))
        _check_error(torch.tensor(metrics["distillation/loss"]), teacher / mask.sum())
