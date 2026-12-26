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
"""Shared strict YAML and command-line configuration loading."""
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


_CORRECTION_OVERRIDES = frozenset(
    f"{mode}.off_policy.{field}"
    for mode in ("async_training", "colocate_async")
    for field in ("mode", "importance_sampling", "max_importance_weight", "rejection",
                  "max_abs_log_ratio", "max_refill_rounds")
)

_OPTIONAL_OVERRIDE_PATHS = _CORRECTION_OVERRIDES | frozenset((
    "async_training.balance_group_tokens", "colocate_async.balance_group_tokens",
    "rollout.vllm.visible_devices", "train.token_log_probs_mode", "train.token_log_probs_chunk_size",
    "train.accelerator.cpu_offload", "train.accelerator.reference_cpu_offload",
    "train.max_tokens_per_micro_batch", "train.old_log_prob_max_tokens_per_micro_batch",
    "train.reference_log_prob_max_tokens_per_micro_batch", "train.balance_dp_tokens",
    "train.accelerator.offload_during_rollout", "logging.trajectory_audit_dir",
))


def _parse_override_value(raw_value: str) -> Any:
    """Parse a CLI override value with YAML scalar/list semantics."""
    return yaml.safe_load(raw_value)


def _apply_override(config: dict[str, Any], override: str) -> None:
    """Apply one strict ``--a.b=value`` override to an existing key."""
    if not override.startswith("--") or "=" not in override:
        raise ValueError(f"Invalid override '{override}'; expected --section.field=value")
    dot_path, raw_value = override[2:].split("=", maxsplit=1)
    keys = dot_path.split(".")
    current: dict[str, Any] = config
    for key in keys[:-1]:
        if key == "off_policy" and key not in current and dot_path in _CORRECTION_OVERRIDES:
            current[key] = {}
        child = current.get(key)
        if not isinstance(child, dict):
            raise ValueError(f"Unknown configuration override path: {dot_path}")
        current = child
    final_key = keys[-1]
    if final_key not in current and dot_path not in _OPTIONAL_OVERRIDE_PATHS:
        raise ValueError(f"Unknown configuration override path: {dot_path}")
    if dot_path in _CORRECTION_OVERRIDES and final_key == "mode" and raw_value == "off":
        current[final_key] = "off"  # YAML would interpret the unquoted mode as a boolean.
    else:
        current[final_key] = _parse_override_value(raw_value)


def load_config(config_path: str, overrides: list[str]) -> dict[str, Any]:
    """Load a YAML mapping and apply strict overrides, rejecting missing files or unknown keys."""
    path = Path(config_path)
    if not path.is_file():
        raise ValueError(f"Configuration file does not exist: {path}")
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    config = deepcopy(loaded)
    for override in overrides:
        _apply_override(config, override)
    return config
