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
"""Learner-side conditional-action correction for both asynchronous GRPO modes."""
from typing import Any

import torch.distributed as dist

from hyper_rl.algorithm.rollout_correction import correction_metrics, prepare_rollout_correction


def correct_async_experience(trainer: Any, experience: Any) -> tuple[Any, dict[str, float], tuple[str, ...]]:
    """Freeze the current learner anchor and agree on whole-group rejections across DP."""
    config = trainer.settings.off_policy
    if config.mode == "off":
        return experience, {}, ()

    # Disjoint sampling may still serve an older publication. The anchor is the
    # current pre-update Actor even if those weights have never been published.
    version = trainer.state.global_step + 1

    def prepare() -> Any:
        """Finish local validation before any diagnostic collective."""
        anchor = trainer.actor.compute_log_probs(experience)
        return prepare_rollout_correction(experience, anchor, config, version)

    experience, analysis = trainer.run_synchronized("fixed rollout correction anchor", prepare)
    world = trainer.parallel_dims.dp_size
    group = trainer.parallel_dims.dp_cp_mesh.get_group() if world > 1 else None
    diagnostics = correction_metrics(analysis, experience.loss_action_mask, config, group=group, world_size=world)
    rejected = [analysis.rejected_groups] * world
    if world > 1 and config.rejection == "group":
        dist.all_gather_object(rejected, analysis.rejected_groups, group=group)
    identities = tuple(sorted({identity for values in rejected for identity in values}))
    diagnostics["off_policy/rejected_groups"] = len(identities)
    trainer.trace.emit("correction_prepared", update=trainer.state.global_step,
                       anchor_version=version, rejected_groups=len(identities))
    return experience, diagnostics, identities
