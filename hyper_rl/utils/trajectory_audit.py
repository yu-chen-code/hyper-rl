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
"""Optional, content-free rollout evidence before balancing or off-policy rejection."""
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping, Optional

import torch

from hyper_rl.data.contracts import ExperienceBatch, Trajectory
from hyper_rl.data.episodes import episode_rows, generation_finish_reason
from hyper_rl.utils.async_audit import state_digest


_REASONS = frozenset(("completed", "max_turns", "environment_truncated", "context_limit",
                      "stop", "length", "max_tokens", "tool_calls", "eos", "error", "abort", "aborted"))
_ROLES = frozenset(("user", "system", "assistant", "tool", "environment"))


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _turns(row: Trajectory, mask: torch.Tensor) -> list[dict]:
    """Map absolute token spans to ordinals in the sampled action stream."""
    spans = []
    cursor = actions = 0
    expected = torch.zeros_like(mask)
    for turn in row.turns:
        start, end = turn.token_start, turn.token_end
        # A terminal environment observation can be empty. A sampled action cannot.
        if (not _integer(start) or not _integer(end) or start != cursor
                or not start <= end <= mask.numel() or (turn.trainable and start == end)):
            raise ValueError("Turn spans must cover the full trajectory without gaps or overlaps")
        if turn.role not in _ROLES or turn.trainable is not (turn.role == "assistant"):
            raise ValueError("Only assistant turns can own sampled actions")
        expected[start:end] = turn.trainable
        next_action = actions + (end - start if turn.trainable else 0)
        spans.append({"role": turn.role, "trainable": turn.trainable, "token_start": start, "token_end": end,
                      "action_start": actions, "action_end": next_action})
        cursor, actions = end, next_action
    if cursor != mask.numel() or not actions or not torch.equal(expected, mask):
        raise ValueError("Turn coverage does not match the training action mask")
    return spans


def _segments(row: Trajectory, asynchronous: bool, step: int) -> list[dict]:
    """Project verified behavior onto a strict allowlist, excluding gateway metadata."""
    version = row.policy_version
    if not _integer(version) or version < 0:
        raise ValueError("Invalid trajectory policy version")
    if not asynchronous:
        if (version != step - 1 or row.worker_policy_version not in (None, version)
                or row.metadata.get("behavior_segments") is not None):
            raise ValueError("Synchronous rollout must use the requested policy")
        return [{"start": 0, "end": int(row.action_mask.sum()), "policy_version": version}]
    # Keep the synchronous entry point independent of the asynchronous runtime.
    from hyper_rl.async_runtime import protocol  # pylint: disable=import-outside-toplevel

    first = _behavior_start(row, step)
    task = protocol.SamplingTask(int(row.group_id), first, first - 1)
    protocol.validate_behavior(row, task)
    return [{key: part[key] for key in ("start", "end", "policy_version", "source_update")}
            for part in protocol.behavior_segments(row, task)]


def _behavior_start(row: Trajectory, step: int) -> int:
    """Recheck actual behavior from its first segment. Dispatch has already checked admission."""
    segments = row.metadata.get("behavior_segments")
    if segments and (not isinstance(segments, (list, tuple)) or not isinstance(segments[0], Mapping)):
        raise ValueError("Invalid behavior segments")
    first = segments[0].get("policy_version") if segments else row.policy_version
    if not _integer(first) or first < 1 or row.policy_version > step:
        raise ValueError("Invalid async behavior policy version")
    return first


def _sampled_scores(
    batch: ExperienceBatch, index: int, row: Trajectory, mask: torch.Tensor,
) -> Optional[dict]:
    """Compare only next-token actions. Missing sampling scores never fall back to an Actor anchor."""
    if batch.rollout_log_probs is None and row.rollout_log_probs is None:
        return None
    if batch.rollout_log_probs is None or row.rollout_log_probs is None:
        raise ValueError("Inconsistent sampling probability availability")
    selected = mask[1:]
    scores = row.rollout_log_probs.detach().cpu()[selected]
    actual = batch.rollout_log_probs[index, :selected.numel()].detach().cpu()[selected]
    if not torch.equal(scores, actual) or not bool(scores.isfinite().all()) or bool((scores > 1e-5).any()):
        raise ValueError("Invalid or misaligned sampled action probabilities")
    return {"count": scores.numel(), "digest": state_digest(scores), "mean": float(scores.float().mean())}


def _check_alignment(batch: ExperienceBatch, index: int, row: Trajectory) -> torch.Tensor:
    """Ensure the compact record describes precisely the tokens and actions sent to the learner."""
    tokens = row.token_ids.detach().cpu()
    length = tokens.numel()
    mask = row.action_mask.detach().cpu().bool()
    attention = batch.attention_mask[index].detach().cpu().bool()
    actions = batch.action_mask[index].detach().cpu().bool()
    if (not torch.equal(batch.sequences[index, :length].detach().cpu(), tokens)
            or not torch.equal(attention[:length], row.attention_mask.detach().cpu().bool())
            or bool(attention[length:].any()) or bool(actions[length:].any())
            or not torch.equal(actions[:length], mask) or bool(mask[0])):
        raise ValueError("Trajectory token or action alignment differs from training inputs")
    reward = batch.rewards[index]
    if not torch.isfinite(reward) or not torch.equal(reward, reward.new_tensor(row.reward)):
        raise ValueError("Trajectory reward differs from the scored batch")
    return mask


def _record(batch: ExperienceBatch, index: int, mode: str, step: int, dp_rank: int) -> dict:
    """Retain pseudonymous join keys, structural fields and aggregate evidence only."""
    row = batch.trajectories[index]
    mask = _check_alignment(batch, index, row)
    turns = _turns(row, mask)
    scores = _sampled_scores(batch, index, row, mask)
    if mode != "sync" and scores is None:
        raise ValueError("Asynchronous rollout requires original sampling probabilities")
    reason = generation_finish_reason(row)
    return {
        "schema": 1, "event": "rollout_candidate", "mode": mode, "candidate_step": step,
        "dp_rank": dp_rank, "row_index": index, "trajectory_digest": state_digest(row.trajectory_id),
        "prompt_digest": state_digest(row.prompt_id), "group_digest": state_digest(row.group_id or row.prompt_id),
        "episode_digest": state_digest(row.metadata.get("episode_id", row.trajectory_id)),
        "call_index": row.metadata.get("call_index", 0), "call_count": row.metadata.get("call_count", 1),
        "policy_version": row.policy_version, "worker_policy_version": row.worker_policy_version,
        "behavior_segments": _segments(row, mode != "sync", step), "turns": turns,
        "token_count": mask.numel(), "token_digest": state_digest(row.token_ids),
        "action_count": int(mask.sum()), "action_mask_digest": state_digest(mask),
        "action_digest": state_digest(row.token_ids.detach().cpu()[mask]), "sampled_log_probs": scores,
        "reward": float(row.reward), "done": bool(row.done), "truncated": bool(row.truncated),
        "terminal_reason": row.terminal_reason if row.terminal_reason in _REASONS else "other",
        "finish_reason": reason if reason in _REASONS else None,
    }


def _episodes(batch: ExperienceBatch, candidates: int) -> list[list[int]]:
    """Validate complete candidate groups and calls while ignoring non-training DP replicas."""
    rows = batch.trajectories
    if len(rows) != batch.sequences.shape[0] or batch.metadata.get("reward_status") == "pending":
        raise ValueError("Trajectory audit requires complete scored rows")
    try:
        episodes = episode_rows(rows)
    except ValueError:
        raise ValueError("Incomplete or inconsistent trajectory episode") from None
    identities = [rows[i].trajectory_id for episode in episodes for i in episode]
    counts = Counter(rows[group[0]].group_id or rows[group[0]].prompt_id for group in episodes)
    if len(set(identities)) != len(identities) or any(size != candidates for size in counts.values()):
        raise ValueError("Duplicate trajectory or incomplete candidate group")
    _check_padding(batch)
    return episodes


def _check_padding(batch: ExperienceBatch) -> None:
    """Do not silently omit real rewards or sampled actions under a padding label."""
    for index, row in enumerate(batch.trajectories):
        if row.metadata.get("dp_padding") and (
            row.reward or batch.rewards[index] or row.action_mask.any() or batch.action_mask[index].any()
        ):
            raise ValueError("DP padding cannot contain rewards or training actions")


def _write_candidates(
    directory: Path, batch: ExperienceBatch, candidates: int, mode: str, step: int, dp_rank: int,
) -> None:
    """Publish one complete file per lease, including retries of the same candidate step."""
    episodes = _episodes(batch, candidates)
    if not episodes:
        return
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    prefix = f"{mode}_candidate_{step}_dp_{dp_rank}_"
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, prefix=prefix,
                                suffix=".tmp", delete=False) as handle:
            pending = Path(handle.name)
            for episode in episodes:
                previous = 0
                for index in episode:
                    record = _record(batch, index, mode, step, dp_rank)
                    if record["behavior_segments"][0]["policy_version"] < previous:
                        raise ValueError("Policy versions regress across episode calls")
                    previous = record["policy_version"]
                    handle.write(json.dumps(record, allow_nan=False) + "\n")
        pending.replace(pending.with_suffix(".jsonl"))
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def record_trajectory_audit(
    config: Mapping[str, Any], rollout: ExperienceBatch, parallel_dims: Any, run_synchronized: Callable,
    *, mode: str, step: int,
) -> None:
    """Record candidates before target construction. All ranks observe any owner failure."""
    directory = config.get("logging", {}).get("trajectory_audit_dir")
    if directory is None:
        return

    def write_owner() -> None:
        if parallel_dims.tp_rank == 0 and getattr(parallel_dims, "cp_rank", 0) == 0:
            _write_candidates(Path(directory), rollout, int(config["rollout"]["num_return_sequences"]),
                              mode, step, parallel_dims.dp_rank)

    run_synchronized("trajectory candidate audit", write_owner)
