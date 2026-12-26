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
"""CPU checks for private, pre-update trajectory evidence."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hyper_rl.config.loader import load_config
from hyper_rl.config.validate import _validate_logging
from hyper_rl.data.contracts import ExperienceBatch, Trajectory, Turn
from hyper_rl.data.experience import build_experience_batch
from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.trainer.colocate_async import ColocateAsyncTrainer
from hyper_rl.trainer.distributed import run_synchronized
from hyper_rl.trainer.fully_async import FullyAsyncTrainer
from hyper_rl.trainer.sync import SyncTrainer
from hyper_rl.utils.trajectory_audit import record_trajectory_audit


def _row(identity: int = 0) -> Trajectory:
    """Use sensitive strings in every untrusted field and include a tool observation."""
    return Trajectory(
        trajectory_id=f"private-call-{identity}", prompt_id="private-prompt", group_id="12",
        policy_version=2, worker_policy_version=2,
        turns=(Turn("user", "private-question", 0, 2, False), Turn("assistant", "private-answer", 2, 4, True),
               Turn("tool", "private-tool", 4, 5, False), Turn("assistant", "private-end", 5, 6, True)),
        token_ids=torch.tensor([55201, 55202, 55203, 55204, 55205, 55206]),
        attention_mask=torch.ones(6, dtype=torch.bool),
        action_mask=torch.tensor([False, False, True, True, False, True]),
        rollout_log_probs=torch.tensor([0.0, -0.25, -0.5, 0.0, -0.75]),
        reward=1.0, reward_components={"private-label": 1.0}, done=True, truncated=False,
        terminal_reason="private-stop", metadata={"finish_reason": "private-finish", "private": "secret"},
    )


def _batch(*rows: Trajectory, asynchronous: bool = False) -> ExperienceBatch:
    settings = GenerationSettings(8, 1.0, 1.0, 0, True, 0, 1)
    return build_experience_batch(rows, 0.25, settings, {}, mixed_policy_versions=asynchronous)


class TestTrajectoryAudit(TestCase):
    """Keep calls and action ordinals verifiable without recording private samples."""

    def setUp(self) -> None:
        directory = Path(mkdtemp())
        self.addCleanup(shutil.rmtree, directory)
        self.path = directory / "audit"
        self.config = {"logging": {"trajectory_audit_dir": str(self.path)}, "rollout": {"num_return_sequences": 1}}
        self.dims = SimpleNamespace(tp_rank=0, cp_rank=0, dp_rank=3)
        self.sync = Mock(side_effect=lambda _label, callback: callback())

    def _audit(self, batch: ExperienceBatch, mode: str = "sync") -> None:
        record_trajectory_audit(self.config, batch, self.dims, self.sync, mode=mode, step=3)

    def _records(self) -> list[dict]:
        return [json.loads(line) for path in self.path.glob("*.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()]

    def test_private_summary_excludes_padding_and_never_substitutes_an_actor_anchor(self) -> None:
        """Only the sampled actions contribute to the statistics, and no raw content is retained."""
        row = _row()
        padding = replace(row, metadata={"dp_padding": True}, reward=0, action_mask=torch.zeros(6, dtype=torch.bool))
        batch = _batch(row, padding)
        self._audit(replace(batch, old_log_probs=torch.zeros_like(batch.rollout_log_probs)))
        record, = self._records()
        self.assertEqual(record["event"], "rollout_candidate")
        self.assertEqual((record["dp_rank"], record["candidate_step"]), (3, 3))
        self.assertEqual((record["token_count"], record["action_count"]), (6, 3))
        self.assertEqual(record["sampled_log_probs"]["mean"], -0.5)
        self.assertEqual([turn["action_end"] for turn in record["turns"]], [0, 2, 2, 3])
        self.assertEqual(record["terminal_reason"], "other")
        self.assertNotIn("private", json.dumps(record))
        self.assertNotIn("token_ids", record)
        self.assertIsNone(record["finish_reason"])
        self._audit(_batch(replace(row, rollout_log_probs=None)))
        self.assertEqual(len(self._records()), 2)
        self.assertIn(None, [item["sampled_log_probs"] for item in self._records()])

    def test_async_turn_versions_calls_and_refills_remain_separate(self) -> None:
        """Both async variants retain complete calls in ordinal order and preserve same-step retries."""
        first = {"start": 0, "end": 1, "policy_version": 1, "source_update": 0, "text": "private-input"}
        second = {"start": 1, "end": 3, "policy_version": 2, "source_update": 1}
        metadata = {"episode_id": "private-episode", "call_count": 2, "async_training": True}
        rows = [replace(_row(index), metadata={**metadata, "call_index": index, "behavior_segments": parts})
                for index, parts in enumerate(((first, second), ({**second, "start": 0},)))]
        batch = _batch(*reversed(rows), asynchronous=True)
        for mode in ("async_training", "colocate_async", "colocate_async"):
            self._audit(batch, mode)
        self.assertEqual(len(list(self.path.glob("*.jsonl"))), 3)
        records = self._records()
        self.assertEqual([row["call_index"] for row in records], [0, 1] * 3)
        self.assertEqual(len({row["episode_digest"] for row in records}), 1)
        self.assertEqual([part["policy_version"] for part in records[0]["behavior_segments"]], [1, 2])
        self.assertNotIn("private", json.dumps(records))

    def test_bad_coverage_and_incomplete_groups_never_publish_partial_files(self) -> None:
        """Reject turn gaps, changed masks, incomplete calls, stale scores and segment gaps."""
        row = _row()
        batch = _batch(row)
        gap = replace(row, turns=(row.turns[0], replace(row.turns[1], token_start=3), *row.turns[2:]))
        empty_action = replace(row, turns=(*row.turns, Turn("assistant", "", 6, 6, True)))
        call = replace(row, metadata={"episode_id": "private", "call_index": 0, "call_count": 2})
        bad_segment = replace(row, metadata={"behavior_segments": [
            {"start": 1, "end": 3, "policy_version": 2, "source_update": 1},
        ]})
        for invalid, mode in (
            (_batch(gap), "sync"),
            (_batch(empty_action), "sync"),
            (replace(batch, action_mask=torch.zeros_like(batch.action_mask)), "sync"),
            (replace(batch, sequences=batch.sequences + 1), "sync"),
            (replace(batch, trajectories=(call,)), "sync"),
            (replace(batch, rollout_log_probs=batch.rollout_log_probs - 1), "sync"),
            (_batch(bad_segment, asynchronous=True), "async_training"),
        ):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self._audit(invalid, mode)
        self.config["rollout"]["num_return_sequences"] = 2
        with self.assertRaisesRegex(ValueError, "candidate group"):
            self._audit(batch)
        with self.assertRaisesRegex(ValueError, "Turn spans"):
            self._audit(_batch(row, replace(gap, trajectory_id="second")))
        self.assertEqual(list(self.path.glob("*")), [])

    def test_disabled_and_nonowner_paths_skip_io_and_failures_reach_peers(self) -> None:
        """The disabled path has no collective. Nonowners must observe owner IO failures."""
        batch = _batch(_row())
        record_trajectory_audit({}, batch, None, self.sync, mode="sync", step=3)
        self.sync.assert_not_called()
        for self.dims.tp_rank, self.dims.cp_rank in ((1, 0), (0, 1)):
            self._audit(batch)
        self.assertEqual(self.sync.call_count, 2)
        self.assertFalse(self.path.exists())

        def gather(output: list, local: object) -> None:
            self.assertIsNone(local)
            output[:] = ["owner IO error", local]

        with patch("hyper_rl.trainer.distributed.dist.get_world_size", return_value=2), patch(
            "hyper_rl.trainer.distributed.dist.all_gather_object", side_effect=gather,
        ), self.assertRaisesRegex(RuntimeError, "owner IO error"):
            record_trajectory_audit(self.config, batch, self.dims, run_synchronized, mode="sync", step=3)

    def test_directory_override_and_validation(self) -> None:
        """YAML recipes can opt in without already declaring the optional logging key."""
        path = self.path.parent / "recipe.yaml"
        path.write_text("logging: {backends: [console], wandb: {}}", encoding="utf-8")
        logging = load_config(str(path), ["--logging.trajectory_audit_dir=artifacts"])["logging"]
        _validate_logging(logging)
        self.assertEqual(logging["trajectory_audit_dir"], "artifacts")
        for value in ("", "   ", False, 42):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "trajectory_audit_dir"):
                _validate_logging({**logging, "trajectory_audit_dir": value})

    def test_all_trainers_record_before_target_construction(self) -> None:
        """Even a subsequently failed candidate is described as collected and never as consumed."""
        sync = SyncTrainer.__new__(SyncTrainer)
        sync.resolved_config = self.config
        sync.parallel_dims = self.dims
        sync._run_rank_synchronized = self.sync
        sync._check_training_rollout(_batch(_row()), 3)
        for trainer_type, method in ((FullyAsyncTrainer, "_update"), (ColocateAsyncTrainer, "_update_actor")):
            trainer = trainer_type.__new__(trainer_type)
            trainer.config = self.config
            trainer.parallel_dims = self.dims
            trainer.state = SimpleNamespace(global_step=2)
            trainer.trace = Mock()
            trainer.run_synchronized = self.sync
            trainer._dp_group_info = None
            trainer._build_batch = trainer._build_local_batch = Mock(return_value=_batch(_row(), asynchronous=True))
            trainer.targets = Mock()
            trainer.targets.prepare.side_effect = RuntimeError("target failure")
            with self.assertRaisesRegex(RuntimeError, "target failure"):
                getattr(trainer, method)(())
        self.assertEqual({item["mode"] for item in self._records()}, {"sync", "async_training", "colocate_async"})
        self.assertEqual({item["event"] for item in self._records()}, {"rollout_candidate"})

    def test_owner_publish_failure_leaves_no_partial_record(self) -> None:
        """A failed atomic rename must propagate and remove the temporary file."""
        with patch.object(Path, "replace", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk"):
            self._audit(_batch(_row()))
        self.assertEqual(list(self.path.iterdir()), [])
