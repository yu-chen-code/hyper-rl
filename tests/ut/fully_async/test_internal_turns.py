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
"""Trainable action boundaries for asynchronous environment episodes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_rl.agentic.core.types import Observation, Transition
from hyper_rl.agentic.envs.environment import ENVIRONMENTS
from hyper_rl.async_runtime.protocol import ExperienceBuffer, SampleGroup, SamplingTask, decode_group
from hyper_rl.config.schema import AsyncTrainingConfig
from hyper_rl.config.validate import validate_async_config, validate_colocate_async_config
from hyper_rl.data.contracts import Message, PromptRecord
from hyper_rl.data.experience import build_experience_batch
from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.rollout.collection import CandidateCollector
from hyper_rl.utils.async_audit import write_rollout_diagnostics
from hyper_rl.utils.trajectory_audit import record_trajectory_audit
from examples.gsm8k.agent import build_gsm8k_environment
from tests.ut.colocate_async.test_colocate_config import recipe as colocated_recipe
from tests.ut.fully_async.test_protocol import recipe as disjoint_recipe


def _segment(version: int, tokens: list[int], reason: str = "stop") -> dict:
    return {"token_ids": tokens, "log_probs": [-token / 100 for token in tokens],
            "finish_reason": reason, "policy_version": version}


class _CalculatorTokenizer:
    """Encode the actual environment feedback and script just the sampled tokens."""

    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text: str, **_kwargs) -> dict:
        return {"input_ids": torch.tensor([[ord(character) for character in text]])}

    @staticmethod
    def decode(ids: list[int], **_kwargs) -> str:
        """Return a tool request and a final answer from two distinct actions."""
        if ids == [7]:
            return '{"tool_calls":[{"id":"sum","function":{"name":"calculator","arguments":{"expression":"2+3"}}}]}'
        if ids == [8]:
            return '{"final_answer":"#### 5"}'
        raise ValueError("Unexpected calculator action")


class _TwoTurns:
    """Keep the environment inputs visible to the test without a distributed engine."""

    def __init__(self) -> None:
        self.indices = []
        self.closed = False

    async def reset(self, context) -> Observation:
        """Start with two non-action tokens."""
        self.indices.append(context.sample_index)
        return Observation("prompt", torch.tensor([10, 11]))

    async def step(self, action, context) -> Transition:
        """Emit feedback outside the policy action span."""
        del action
        self.indices.append(context.episode.sample_index)
        return Transition(Observation("tool", torch.tensor([31 + context.turn_index])),
                          float(context.turn_index), context.turn_index == 1)

    async def close(self) -> None:
        """Expose completion and cleanup to negative tests."""
        self.closed = True


class TestInternalTurns(unittest.TestCase):
    """Exercise the actual collector, runner, experience builder and IPC envelope."""

    def setUp(self) -> None:
        """Set up an isolated two-turn environment with a larger turn budget."""
        self.config = disjoint_recipe()
        self.config["agentic"].update(environment="feedback", max_turns=4, interaction_mode="multi_turn",
                                      max_observation_tokens=2, max_episode_tokens=12)
        self.config["train"]["seed"] = 12
        self.config["rollout"]["max_new_tokens"] = 4
        self.client = Mock(operation_timeout=2)
        self.task = SamplingTask(0, 1, 0)
        self.environment = _TwoTurns()

    def _collect(self, parts: list[dict], index: int = 1):
        self.client.generate_segment.side_effect = parts
        prompt = PromptRecord("0", (Message("user", "question"),), metadata={"source_prompt_id": "q"})
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2, decode=lambda ids, **kwargs: str(ids))
        with patch.object(ENVIRONMENTS, "build", return_value=self.environment):
            rows = CandidateCollector(self.config, self.client).generate(self.task, prompt, index, tokenizer)
        self.assertEqual(len(rows), 1)
        self.assertTrue(self.environment.closed)
        return rows[0]

    def test_continuations_and_tool_feedback_keep_exact_action_offsets(self) -> None:
        """Check EOS trimming, crossing publications and no dummy third request."""
        row = self._collect([_segment(1, [7], "abort"), _segment(2, [8, 2, 99]), _segment(3, [9])])
        self.assertEqual(self.environment.indices, [1, 1, 1])
        self.assertEqual([call.args[0]["prompt_token_ids"] for call in self.client.generate_segment.call_args_list],
                         [[10, 11], [10, 11, 7], [10, 11, 7, 8, 2, 31]])
        self.assertEqual(row.token_ids.tolist(), [10, 11, 7, 8, 2, 31, 9, 32])
        self.assertEqual(row.action_mask.tolist(), [False, False, True, True, True, False, True, False])
        torch.testing.assert_close(row.rollout_log_probs, torch.tensor([0., -.07, -.08, -.02, 0., -.09, 0.]),
                                   rtol=0., atol=0.)
        self.assertEqual((row.reward, row.policy_version, row.worker_policy_version), (1., 3, 3))
        self.assertEqual(row.metadata["partial_interruptions"], 1)
        self.assertEqual([(p["start"], p["end"], p["policy_version"]) for p in row.metadata["behavior_segments"]],
                         [(0, 1, 1), (1, 3, 2), (3, 4, 3)])
        self.assertEqual(row.metadata["source_prompt_id"], "q")

    def test_response_limit_is_per_action(self) -> None:
        """A truncated first request remains visible even when the last one stops normally."""
        row = self._collect([_segment(1, [7, 8], "length"), _segment(2, [9, 10])])
        batch = SimpleNamespace(trajectories=[row], advantages=torch.ones(1, 1), loss_action_mask=torch.ones(1, 1))
        with TemporaryDirectory() as directory:
            write_rollout_diagnostics(batch, directory, 1, 0, 4)
            record = json.loads((Path(directory) / "step_1_rank_0.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(record["response_tokens"], 4)
        self.assertFalse(record["length_limit_hit"])
        self.assertTrue(record["generation_length_limited"])

    def test_oldest_action_controls_group_age_after_transport(self) -> None:
        """An apparently fresh last response cannot rescue an expired first action."""
        buffer = ExperienceBuffer(AsyncTrainingConfig(max_policy_lag_updates=1), 2)
        self.task = buffer.reserve(1, 0)
        first = self._collect([_segment(1, [7]), _segment(3, [8])], 0)
        self.environment = _TwoTurns()
        second = self._collect([_segment(3, [7]), _segment(3, [9])])
        data = SampleGroup(self.task, (first, second), 0.1).encode(2, 65536)
        self.assertEqual(decode_group(data, 2, 65536).source_updates, (0, 2, 2, 2))
        buffer.accept(data)
        self.assertEqual(buffer.evict_stale(2), 1)
        self.assertFalse(buffer.ready)

    def _check_terminal_audit(self, row) -> None:
        settings = GenerationSettings(4, 1., 1., 0, True, 0, 2, collect_log_probs=True)
        batch = build_experience_batch((row,), 0.1, settings, {}, mixed_policy_versions=True)
        with TemporaryDirectory() as directory:
            config = {"logging": {"trajectory_audit_dir": directory}, "rollout": {"num_return_sequences": 1}}
            dims = SimpleNamespace(dp_rank=0, tp_rank=0, cp_rank=0)
            record_trajectory_audit(config, batch, dims, lambda _, call: call(),
                                    mode="async_training", step=row.policy_version)
            path, = Path(directory).glob("*.jsonl")
            record = json.loads(path.read_text(encoding="utf-8"))
        terminal = record["turns"][-1]
        self.assertFalse(terminal["trainable"])
        self.assertEqual(terminal["token_start"], terminal["token_end"])
        self.assertEqual(terminal["token_end"], row.token_ids.numel())
        self.assertEqual(terminal["action_start"], terminal["action_end"])
        self.assertEqual(terminal["action_end"], int(row.action_mask.sum()))

    def test_gsm8k_single_turn_terminal_observation_is_auditable(self) -> None:
        """A successful single-turn episode ends in a real empty environment turn."""
        self.config["agentic"].update(environment="gsm8k_tools", interaction_mode="single_turn", max_turns=1)
        prompt = PromptRecord("0", (Message("user", "2+3?"),), "5",
                              {"source_prompt_id": "single", "input_ids": torch.tensor([10, 11])})
        self.client.generate_segment.side_effect = [_segment(1, [8])]
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2, decode=lambda *_a, **_kw: "#### 5")
        with patch.object(ENVIRONMENTS, "build", side_effect=lambda _, ctx: build_gsm8k_environment(ctx)):
            row, = CandidateCollector(self.config, self.client).generate(self.task, prompt, 0, tokenizer)
        self.assertEqual(row.reward, 1.)
        self._check_terminal_audit(row)

    def test_gsm8k_tool_reward_uses_unmodified_feedback(self) -> None:
        """Drive a real calculator tool and reward with an HTTP service fixture."""
        self.config["agentic"].update(environment="gsm8k_tools", max_episode_tokens=2048,
                                      max_observation_tokens=512)
        self.client.generate_segment.side_effect = [_segment(1, [7]), _segment(2, [8])]
        prompt = PromptRecord("0", (Message("user", "2+3?"),), "5", {"source_prompt_id": "calculator"})
        with patch.object(ENVIRONMENTS, "build", side_effect=lambda _, ctx: build_gsm8k_environment(ctx)):
            row, = CandidateCollector(self.config, self.client).generate(self.task, prompt, 0, _CalculatorTokenizer())
        self.assertEqual((row.reward, row.metadata["tool_success_count"]), (1., 1))
        self.assertEqual(row.token_ids[row.action_mask].tolist(), [7, 8])
        self.assertEqual(self.client.generate_segment.call_count, 2)
        second = self.client.generate_segment.call_args.args[0]["prompt_token_ids"]
        self.assertEqual(second, row.token_ids[:row.turns[-2].token_start].tolist())
        self.assertIn("5", row.turns[2].content)
        self._check_terminal_audit(row)

    def test_context_exhaustion_does_not_sample_dummy_actions(self) -> None:
        """Filling the budget with feedback stops the next request before admission."""
        self.config["agentic"]["max_episode_tokens"] = 4
        row = self._collect([_segment(1, [7])])
        self.assertEqual(row.terminal_reason, "context_limit")
        self.assertEqual(self.client.generate_segment.call_count, 1)
        self.assertEqual(self.client.generate_segment.call_args.args[0]["max_tokens"], 2)
        self.assertEqual(row.metadata["behavior_segments"][0]["end"], 1)

    def test_empty_or_regressing_responses_close_the_environment(self) -> None:
        """Do not reward an infrastructure failure as an empty model action."""
        for part in (_segment(1, [8]), _segment(2, []), _segment(True, [9])):
            with self.subTest(part=part):
                self.environment = _TwoTurns()
                with self.assertRaisesRegex(ValueError, "version|no sampled"):
                    self._collect([_segment(2, [7]), part])
                self.assertTrue(self.environment.closed)

    def test_model_context_caps_generation_and_ignore_eos_keeps_actions(self) -> None:
        """Keep the full response if EOS is disabled, stopping at the model limit."""
        self.config["rollout"]["vllm"]["max_model_len"] = 5
        self.config["rollout"]["ignore_eos"] = True
        row = self._collect([_segment(1, [7, 2, 8], "length")])
        self.assertEqual(self.client.generate_segment.call_args.args[0]["max_tokens"], 3)
        self.assertEqual(row.token_ids.tolist(), [10, 11, 7, 2, 8])
        self.assertEqual(row.metadata["behavior_segments"][0]["end"], 3)
        self.assertEqual(row.terminal_reason, "context_limit")

    def test_both_schedulers_validate_interaction_modes(self) -> None:
        """Both schedulers use the same producer and preserve single-turn restrictions."""
        for recipe, validate in ((colocated_recipe, validate_colocate_async_config),
                                 (disjoint_recipe, validate_async_config)):
            config = recipe()
            config["agentic"].update(max_turns=3, interaction_mode="multi_turn")
            validate(config)
            del config["agentic"]["interaction_mode"]
            validate(config)
            for mode in ("single_turn", "invalid"):
                config["agentic"]["interaction_mode"] = mode
                with self.assertRaises(ValueError):
                    validate(config)
