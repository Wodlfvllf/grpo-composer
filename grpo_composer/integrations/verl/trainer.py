"""Custom VERL trainer extensions for grpo_composer.

This module adds a single extensible trainer surface on top of VERL's
RayPPOTrainer and patches module-level compute_advantage to support
composer-specific advantage/reward contexts.
"""

from __future__ import annotations

from abc import ABC
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional
from pathlib import Path
import time
from tqdm import tqdm
import os
import json
import numpy as np
import torch
from .reward_ranker import BaseRanker, HeuristicRanker, RRMRanker, ensure_reward_ranks
from .advantages import lead_advantage_function
from .rewards_registry import _REWARD_TRANSFORMS, _build_gdpo_channels, _build_lead_rewards, _sequence_rewards_from_token
from .composer_workers import ComposerActorRolloutRefWorker
import json
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pprint import pprint
from typing import Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger

_VERL_IMPORT_ERROR: Optional[Exception] = None
try:
    from verl.trainer.ppo import core_algos
    from verl.trainer.ppo.core_algos import AdvantageEstimator
    import verl.trainer.ppo.ray_trainer as ray_trainer_module
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_response_mask, apply_kl_penalty
except Exception as exc:  # pragma: no cover - exercised when verl is absent
    _VERL_IMPORT_ERROR = exc
    core_algos = None
    AdvantageEstimator = None
    ray_trainer_module = None

    class RayPPOTrainer:  # type: ignore[override]
        """Fallback stub so this module can be imported without verl installed."""

        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError(
                "ComposerRayPPOTrainer requires `verl` to be installed. "
                f"Original import error: {_VERL_IMPORT_ERROR!r}"
            )


def _is_wandb_auth_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    exc_name = type(exc).__name__.lower()
    return (
        "401" in msg
        or "not logged in" in msg
        or "permission_error" in msg
        or "upsertbucket" in msg
        or exc_name == "commerror"
    )


def _to_metric_scalar(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.number)):
        return float(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            try:
                return float(value.detach().item())
            except Exception:
                return None
        return None
    return None


class _StepMetricsCsvWriter:
    """Append step metrics in long CSV format: wall_time,step,metric,value."""

    def __init__(self, path: str, resume_up_to_step: int | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        preserved_rows: list[list[str]] = []
        if self.path.exists():
            if resume_up_to_step is not None and resume_up_to_step >= 0:
                try:
                    with self.path.open("r", newline="", encoding="utf-8") as rfh:
                        reader = csv.reader(rfh)
                        header = next(reader, None)
                        if header == ["wall_time", "step", "metric", "value"]:
                            for row in reader:
                                if len(row) == 4:
                                    try:
                                        if int(float(row[1])) <= int(resume_up_to_step):
                                            preserved_rows.append(row)
                                    except Exception:
                                        pass
                except Exception:
                    preserved_rows = []
            if not preserved_rows:
                ts = time.strftime("%Y%m%d_%H%M%S")
                backup = self.path.with_name(f"{self.path.stem}_{ts}{self.path.suffix}")
                self.path.rename(backup)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(["wall_time", "step", "metric", "value"])
        if preserved_rows:
            self._writer.writerows(preserved_rows)
        self._fh.flush()
        try:
            os.fsync(self._fh.fileno())
        except Exception:
            pass

    def write(self, step: Any, metrics: Any) -> None:
        if not isinstance(metrics, dict):
            return
        wall_time = time.time()
        wrote = False
        
        # Also print core metrics to console so user can see them immediately
        # even if Ray Actor is SIGKILLed before file closes.
        if step is not None:
            core_metrics = {
                k: v for k, v in metrics.items() 
                if k in ("actor/entropy", "actor/clip_frac", "actor/approx_kl_with_ref", "critic/loss", "reward/composer_sequence_rewards_mean") or k.startswith("training/")
            }
            core_str = " | ".join(f"{k}: {_to_metric_scalar(v):.4f}" for k, v in core_metrics.items() if _to_metric_scalar(v) is not None)
            if core_str:
                print(f"[{time.strftime('%H:%M:%S')}] Step {step} Metrics: {core_str}")

        for metric_name, metric_value in metrics.items():
            scalar = _to_metric_scalar(metric_value)
            if scalar is None:
                continue
            self._writer.writerow([wall_time, step, str(metric_name), scalar])
            wrote = True
        
        if wrote:
            self._fh.flush()
            try:
                os.fsync(self._fh.fileno()) # Force network sync for Modal Volumes!
            except Exception:
                pass

    def close(self) -> None:
        try:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
        except Exception:
            pass


def _build_tracking_with_csv_fallback(
    original_tracking_cls: Any, csv_path: str, resume_up_to_step: int | None = None
):
    class _TrackingWithCsvFallback:
        def __init__(self, *args, **kwargs):
            self._csv = _StepMetricsCsvWriter(csv_path, resume_up_to_step=resume_up_to_step)
            self._impl = None
            if original_tracking_cls is None:
                print(
                    "[grpo_composer] Tracking backend: csv-only "
                    f"(no upstream Tracking class). csv={csv_path}"
                )
                return
            try:
                # veRL's Tracking.__init__ calls wandb.init() without
                # wandb.login() first. In Ray worker processes the .netrc
                # file doesn't exist, so wandb.init() fails with a 401
                # upsertBucket error even when WANDB_API_KEY is in the env.
                # Explicitly login before delegating to the Tracking class.
                _wandb_key = os.environ.get("WANDB_API_KEY", "").strip()
                if _wandb_key:
                    try:
                        import wandb
                        wandb.login(key=_wandb_key, relogin=True)
                    except Exception as _login_exc:
                        print(f"[grpo_composer] wandb.login() failed: {_login_exc}")
                self._impl = original_tracking_cls(*args, **kwargs)
                print(
                    "[grpo_composer] Tracking backend: upstream+csv "
                    f"(W&B expected if configured). csv={csv_path}"
                )
            except Exception as exc:
                reason = "auth/permission (INVALID KEY OR ENTITY)" if _is_wandb_auth_error(exc) else "tracking backend"
                if _is_wandb_auth_error(exc):
                    print(
                        "\n🚨 [CRITICAL W&B ERROR] WANDB_API_KEY is present in the environment, "
                        "but the W&B backend rejected it with HTTP 401 'user is not logged in'.\n"
                        "This means exactly one of two things:\n"
                        "  1. The API key in your Modal Secret is expired, revoked, or has leading/trailing spaces.\n"
                        "  2. You are setting WANDB_ENTITY to a team name you do not have permission to write to.\n"
                        "Please go to your Modal Secrets dashboard, delete the 'wandb' secret, and re-create it perfectly!\n"
                    )
                print(
                    "[grpo_composer] Tracking init failed "
                    f"({reason}). Continuing with CSV-only logging at {csv_path}. error={exc}"
                )

        def log(self, data, step=None, *args, **kwargs):
            self._csv.write(step, data)
            if self._impl is not None:
                try:
                    return self._impl.log(data, step=step, *args, **kwargs)
                except Exception as exc:
                    reason = "auth/permission" if _is_wandb_auth_error(exc) else "tracking backend"
                    print(
                        "[grpo_composer] Tracking log failed "
                        f"({reason}). Continuing CSV-only. error={exc}"
                    )
                    self._impl = None
                    return None
            return None

        def finish(self):
            try:
                if self._impl is not None and hasattr(self._impl, "finish"):
                    self._impl.finish()
            finally:
                self._csv.close()

    return _TrackingWithCsvFallback


# Shared helpers (definitions live in .utils; aliased here for legacy call sites).
from .utils import (  # noqa: E402
    _cfg_get,
    _cfg_get_nested,
    _shape_debug,
    _strict_validation_enabled,
    _to_bool_flag,
)


def _dapo_debug_enabled(config: Any) -> bool:
    cfg_flag = _cfg_get_nested(config, ("algorithm", "filter_groups", "debug"), None)
    if cfg_flag is not None:
        return _to_bool_flag(cfg_flag, default=False)
    return _to_bool_flag(os.environ.get("GRPO_COMPOSER_DAPO_DEBUG", "0"), default=False)


def _dapo_debug(config: Any, message: str) -> None:
    if _dapo_debug_enabled(config):
        print(f"[DAPO DEBUG] {message}", flush=True)


def _maybe_get(data: Any, key: str):
    if hasattr(data, "batch") and key in data.batch.keys():
        return data.batch[key]
    if hasattr(data, "non_tensor_batch") and key in data.non_tensor_batch:
        return data.non_tensor_batch[key]
    return None


def _set_batch_tensor(data: Any, key: str, value: torch.Tensor) -> None:
    if not hasattr(data, "batch"):
        raise ValueError("Data object missing `batch` for tensor assignment")
    data.batch[key] = value


def _set_non_tensor(data: Any, key: str, value: Any) -> None:
    if not hasattr(data, "non_tensor_batch"):
        raise ValueError("Data object missing `non_tensor_batch` for non-tensor assignment")
    data.non_tensor_batch[key] = value


def _get_uid_groups(data: Any, batch_size: int) -> dict[Any, list[int]]:
    uid = None
    if hasattr(data, "non_tensor_batch") and "uid" in data.non_tensor_batch:
        uid = data.non_tensor_batch["uid"]
    elif hasattr(data, "batch") and "uid" in data.batch.keys():
        uid = data.batch["uid"]

    if uid is None:
        return {i: [i] for i in range(batch_size)}

    if isinstance(uid, torch.Tensor):
        uid_arr = uid.detach().cpu().numpy()
    else:
        uid_arr = np.asarray(uid)

    if uid_arr.ndim != 1 or uid_arr.shape[0] != batch_size:
        raise ValueError(f"uid must be shape (bs,), got {uid_arr.shape} for batch size {batch_size}")

    groups: dict[Any, list[int]] = defaultdict(list)
    for i, key in enumerate(uid_arr.tolist()):
        groups[key].append(i)
    return groups




def _local_cfg_get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            val = getter(key, None)
            if val is not None:
                return val
        except TypeError:
            pass
    return getattr(obj, key, None)


def _parse_reward_pipeline(config: Any) -> list[str]:
    # Check explicit config (and nested config.composer) for both aliases before
    # falling back to global _COMPOSER_CONFIG, so a stale global alias cannot
    # shadow an explicit local `reward_pipeline` key.
    pipeline = _local_cfg_get(config, "composer_reward_pipeline")
    if pipeline is None:
        pipeline = _local_cfg_get(config, "reward_pipeline")

    if pipeline is None:
        nested = _local_cfg_get(config, "composer")
        pipeline = _local_cfg_get(nested, "composer_reward_pipeline")
        if pipeline is None:
            pipeline = _local_cfg_get(nested, "reward_pipeline")

    if pipeline is None:
        pipeline = _cfg_get(config, "composer_reward_pipeline", None)
    if pipeline is None:
        pipeline = _cfg_get(config, "reward_pipeline", [])

    if isinstance(pipeline, str):
        pipeline = [item.strip() for item in pipeline.split(",") if item.strip()]
    return list(pipeline or [])


def _reward_pipeline_requires_hidden_states(config: Any) -> bool:
    if "diversity_adjusted" not in set(_parse_reward_pipeline(config)):
        return False
    nested = _cfg_get(config, "composer", None)
    embedding_source = _cfg_get(
        config,
        "diversity_embedding_source",
        _cfg_get(nested, "diversity_embedding_source", "actor_hidden"),
    )
    return str(embedding_source).strip().lower() in {"actor_hidden", "hidden_states"}


def _gdpo_filter_values(data: Any, config: Any) -> np.ndarray:
    if _parse_reward_pipeline(config) != ["multi_reward"]:
        raise ValueError("gdpo_rewards filtering requires the multi_reward pipeline alone")
    channels = _build_gdpo_channels(data, config)
    weights = config.get("multi_reward_weights", [1.0] * channels.shape[1])
    active = torch.as_tensor(weights, device=channels.device) != 0
    if active.shape != (channels.shape[1],):
        raise ValueError("GDPO requires one weight for each of correctness and length")
    if not active.any():
        raise ValueError("GDPO filtering requires at least one nonzero reward weight")
    return channels[:, active].detach().cpu().numpy()


def _lead_filter_values(data: Any, config: Any, rollout_n: int) -> tuple[np.ndarray, torch.Tensor]:
    if _parse_reward_pipeline(config) != ["length_dependent"]:
        raise ValueError("lead_rewards filtering requires the length_dependent pipeline alone")
    groups = _get_uid_groups(data, data.batch["response_mask"].shape[0])
    if rollout_n < 2 or any(len(rows) != rollout_n for rows in groups.values()):
        raise ValueError("LEAD filtering requires complete groups of at least two responses")
    rewards = _build_lead_rewards(data, config)
    data.batch["lead_rewards"] = rewards
    # Keep only scalar diagnostics from discarded rows, not the rollout tensors.
    lengths = data.batch["response_mask"].sum(dim=-1)
    indices = torch.tensor(list(groups.values()), device=rewards.device)
    stats = torch.stack((rewards, lengths), dim=-1)[indices]
    return rewards.detach().cpu().numpy(), stats


def _lead_metrics(batches: list[torch.Tensor], config: Any) -> dict[str, float]:
    rewards, lengths = torch.cat(batches).unbind(dim=-1)
    correct = rewards > 0
    rates = correct.float().mean(dim=1)
    constant = rewards.amin(dim=1) == rewards.amax(dim=1)
    positive, negative = lead_advantage_function(config).difficulty_weights(rates)
    metrics = {
        "lead/pass_rate_mean": rates.mean().item(),
        "lead/positive_weight_mean": positive.mean().item(),
        "lead/negative_weight_mean": negative.mean().item(),
        "lead/all_correct_group_ratio": (rates == 1).float().mean().item(),
        "lead/all_wrong_group_ratio": (rates == 0).float().mean().item(),
        "lead/length_only_group_ratio": ((rates == 1) & ~constant).float().mean().item(),
        "lead/zero_variance_group_ratio": constant.float().mean().item(),
    }
    if correct.any():
        metrics["lead/correct_length_mean"] = lengths[correct].mean().item()
        metrics["lead/length_reward_mean"] = rewards[correct].mean().item()
        metrics["lead/length_reward_std"] = rewards[correct].std(unbiased=False).item()
    if (~correct).any():
        metrics["lead/incorrect_length_mean"] = lengths[~correct].mean().item()
    return metrics


def _varying_prompt_uids(uids: np.ndarray, values: np.ndarray) -> list[Any]:
    grouped = defaultdict(list)
    for uid, value in zip(uids, values, strict=True):
        grouped[uid].append(value)
    return [
        uid for uid, rows in grouped.items()
        if (len(rows) == 1 and values.ndim == 1) or np.any(np.asarray(rows) != rows[0])
    ]


def _apply_reward_pipeline(data: Any, config: Any, tokenizer: Any = None) -> Any:
    pipeline = _parse_reward_pipeline(config)
    
    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print(f"🛠️ [DEBUG] Loading Reward Pipeline: {pipeline}")
        
    for transform_name in pipeline:
        transform = _REWARD_TRANSFORMS.get(transform_name)
        if transform is None:
            raise ValueError(
                f"Unknown composer reward transform '{transform_name}'. "
                f"Available: {sorted(_REWARD_TRANSFORMS.keys())}"
            )
            
        if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
            print(f"🛠️ [DEBUG] Executing Reward Transform: {transform_name}")

        if transform_name == "diversity_adjusted":
            transform(data, config, tokenizer=tokenizer)
        else:
            transform(data, config)
    return data


def _inject_standard_composer_context(data: Any) -> None:
    token_level_rewards = _maybe_get(data, "token_level_rewards")
    response_mask = _maybe_get(data, "response_mask")
    if isinstance(token_level_rewards, torch.Tensor) and isinstance(response_mask, torch.Tensor):
        if token_level_rewards.shape == response_mask.shape:
            sequence_rewards = _sequence_rewards_from_token(token_level_rewards, response_mask)
            _set_batch_tensor(data, "composer_sequence_rewards", sequence_rewards)

    # Carry commonly used auxiliary tensors under composer_* aliases.
    for src_key, dst_key in [
        ("old_log_probs", "composer_old_log_probs"),
        ("reward_baselines", "composer_reward_baselines"),
        ("sum_pi_squared", "composer_sum_pi_squared"),
        ("reference_rewards", "composer_reference_rewards"),
        ("multi_rewards", "composer_multi_rewards"),
        ("strata", "composer_strata"),
        ("stratum_ids", "composer_strata"),
        ("log_probs_aug", "composer_log_probs_aug"),
        ("mask_aug", "composer_mask_aug"),
    ]:
        value = _maybe_get(data, src_key)
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            _set_batch_tensor(data, dst_key, value)
        else:
            _set_non_tensor(data, dst_key, value)


def _collect_adv_optional_kwargs(data: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}

    if hasattr(data, "non_tensor_batch") and "uid" in data.non_tensor_batch:
        kwargs["index"] = data.non_tensor_batch["uid"]

    for batch_key, kwarg_key in [
        ("reward_baselines", "reward_baselines"),
        ("sum_pi_squared", "sum_pi_squared"),
        ("rollout_is_weights", "rollout_is_weights"),
        ("composer_multi_rewards", "multi_rewards"),
        ("multi_rewards", "multi_rewards"),
        ("composer_reference_rewards", "reference_rewards"),
        ("reference_rewards", "reference_rewards"),
        ("composer_old_log_probs", "old_log_probs"),
        ("old_log_probs", "old_log_probs"),
        ("composer_correctness", "correctness"),
        ("correctness", "correctness"),
        ("composer_strata", "strata"),
        ("strata", "strata"),
        ("stratum_ids", "strata"),
    ]:
        value = _maybe_get(data, batch_key)
        
        # If veRL stripped it from `.batch`, check `.non_tensor_batch` (used for PVPO reference hook)
        if value is None and hasattr(data, "non_tensor_batch") and batch_key in data.non_tensor_batch:
            value = data.non_tensor_batch[batch_key]
            
        if value is not None:
            kwargs[kwarg_key] = value

    return kwargs

def build_ranker(composer_cfg: Any) -> BaseRanker | None:
    ranking_type = str(_cfg_get(composer_cfg, "ranking_type", "")).strip().lower()
    if not ranking_type:
        return None
    if ranking_type == "heuristic":
        return HeuristicRanker()
    if ranking_type == "rrm":
        worker = _cfg_get(composer_cfg, "ranking_worker", None)
        if worker is None:
            raise ValueError(
                "ranking_type='rrm' requires an initialized ranking_worker (Ray actor). "
                "Use ranking_type='heuristic' for the current safe integration."
            )
        return RRMRanker(worker)
    raise ValueError(f"Unknown ranking_type '{ranking_type}'. Expected one of: heuristic, rrm")


def _compute_grpo_outcome_advantage_fp64(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    *,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically exact GRPO outcome advantage in float64 with constant-group zero guard.

    Prevents IEEE-754 float32 sequential-reduction ULP drift on non-binary
    identical-score groups (e.g., ``[2.8f] * 8`` summing to ``22.3999977f`` on
    x86_64 CPU, where ``(x - mean) / (std + 1e-6)`` produced a phantom ``+0.19``
    advantage on every 8/8 prompt instead of exact ``0.0``).
    """
    out_dtype = token_level_rewards.dtype
    scores_f64 = (token_level_rewards * response_mask).to(torch.float64).sum(dim=-1)
    adv_seq = torch.zeros_like(scores_f64)

    groups: dict[Any, list[int]] = defaultdict(list)
    for i in range(int(scores_f64.shape[0])):
        groups[index[i]].append(i)

    with torch.no_grad():
        for indices in groups.values():
            idx = torch.as_tensor(indices, device=scores_f64.device, dtype=torch.long)
            group_scores = scores_f64.index_select(0, idx)
            if len(indices) == 1:
                if norm_adv_by_std_in_grpo:
                    adv_seq[idx] = group_scores / (1.0 + epsilon)
                else:
                    adv_seq[idx] = group_scores
                continue

            # Exact constant-group guard: identical rewards in a group always have 0 advantage.
            if bool((group_scores.max() == group_scores.min()).item()):
                adv_seq[idx] = 0.0
                continue

            mean = group_scores.mean()
            if norm_adv_by_std_in_grpo:
                std = group_scores.std()
                adv_seq[idx] = (group_scores - mean) / (std + epsilon)
            else:
                adv_seq[idx] = group_scores - mean

    advantages = adv_seq.to(dtype=out_dtype).unsqueeze(-1) * response_mask
    return advantages, advantages


def composer_compute_advantage(
    data: Any,
    adv_estimator: Any,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[Any] = None,
    ranker: BaseRanker | None = None,
    tokenizer: Any = None,
    metrics: dict[str, float] | None = None,
):
    if core_algos is None or AdvantageEstimator is None or ray_trainer_module is None:
        raise RuntimeError(
            "composer_compute_advantage requires verl to be installed. "
            f"Original import error: {_VERL_IMPORT_ERROR!r}"
        )

    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print("🛠️ [DEBUG] composer_compute_advantage IS BEING CALLED SUCCESSFULLY!")

    # Ensure custom advantage estimators are registered in this process
    # (TaskRunner is a separate Ray actor where train_grpo.py's top-level
    # import hasn't run).
    import importlib

    importlib.import_module("grpo_composer.integrations.verl.advantages")

    # ── uid fixup ──────────────────────────────────────────────────────
    # veRL's RayPPOTrainer.fit() assigns uid *before* DataProto.repeat(),
    # expecting repeat(interleave=True) to replicate non_tensor_batch.
    # Some veRL versions do NOT replicate non_tensor_batch, leaving every
    # row with a unique uid (hist={1: total_rows}) — no grouping at all.
    # Detect this and reconstruct per-prompt uids from num_repeat.
    resolved_num_repeat = int(num_repeat) if num_repeat is not None else 1
    if resolved_num_repeat <= 1:
        meta_info = getattr(data, "meta_info", None)
        for _mi_key in ("rollout_n", "n"):
            _candidate = None
            if isinstance(meta_info, dict):
                _candidate = meta_info.get(_mi_key)
            else:
                _getter = getattr(meta_info, "get", None)
                if callable(_getter):
                    try:
                        _candidate = _getter(_mi_key, None)
                    except Exception:
                        pass
            if _candidate is not None:
                try:
                    _candidate_int = int(_candidate)
                except Exception:
                    _candidate_int = 1
                if _candidate_int > 1:
                    resolved_num_repeat = _candidate_int
                    break

    if resolved_num_repeat <= 1:
        _cfg_rollout_n = _cfg_get_nested(config, ("actor_rollout_ref", "rollout", "n"), None)
        if _cfg_rollout_n is not None:
            try:
                _cfg_rollout_n = int(_cfg_rollout_n)
            except Exception:
                _cfg_rollout_n = 1
            if _cfg_rollout_n > 1:
                resolved_num_repeat = _cfg_rollout_n

    if resolved_num_repeat <= 1:
        _composer_rollout_n = _cfg_get(_cfg_get(config, "composer", None), "rollout_n", None)
        if _composer_rollout_n is not None:
            try:
                _composer_rollout_n = int(_composer_rollout_n)
            except Exception:
                _composer_rollout_n = 1
            if _composer_rollout_n > 1:
                resolved_num_repeat = _composer_rollout_n

    if resolved_num_repeat <= 1:
        _cfg_env = os.environ.get("GRPO_COMPOSER_ROLLOUT_N")
        if _cfg_env is not None:
            try:
                _env_n = int(_cfg_env)
            except ValueError:
                _env_n = 1
            if _env_n > 1:
                resolved_num_repeat = _env_n

    _has_uid = (
        hasattr(data, "non_tensor_batch")
        and data.non_tensor_batch is not None
        and "uid" in data.non_tensor_batch
    )
    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print(f"[composer-debug] uid fixup check: num_repeat={resolved_num_repeat} has_uid={_has_uid}")
    if resolved_num_repeat > 1 and _has_uid:
        uid_raw = data.non_tensor_batch["uid"]
        uid_arr = np.asarray(uid_raw)
        total_rows = uid_arr.shape[0]
        unique_count = len(set(uid_arr.tolist()))
        if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
            print(f"[composer-debug] uid fixup pre: total={total_rows} unique={unique_count}")
        if unique_count == total_rows and total_rows % resolved_num_repeat == 0:
            # Every row is unique → repeat() didn't propagate non_tensor_batch.
            # Reconstruct: rows are interleaved, so row i belongs to prompt i // num_repeat.
            num_prompts = total_rows // resolved_num_repeat
            fixed_uid = np.array(
                [uid_arr[i * resolved_num_repeat] for i in range(num_prompts) for _ in range(resolved_num_repeat)],
                dtype=uid_arr.dtype,
            )
            data.non_tensor_batch["uid"] = fixed_uid
            if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
                fixed_unique = len(set(fixed_uid.tolist()))
                print(
                    f"[composer-debug] uid fixup: {total_rows} rows had {unique_count} unique uids "
                    f"→ reconstructed {fixed_unique} unique uids (num_repeat={resolved_num_repeat})"
                )

    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print(data.batch.keys())

    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = ray_trainer_module.compute_response_mask(data)

    needs_hidden_states = _reward_pipeline_requires_hidden_states(config)
    has_hidden_states = "hidden_states" in data.batch and data.batch["hidden_states"] is not None
    if needs_hidden_states and not has_hidden_states:
        raise ValueError(
            "Hidden states missing before advantage computation for diversity_adjusted reward pipeline."
        )

    if has_hidden_states and "response_hidden_states" not in data.batch:
        data.batch["response_hidden_states"] = data.batch["hidden_states"]
        
    if ranker is not None:
        ensure_reward_ranks(
            data,
            ranker,
            tokenizer=tokenizer,
            config=config,
            debug=os.environ.get("GRPO_COMPOSER_DEBUG") == "1",
        )
    
    data = _apply_reward_pipeline(data, config, tokenizer=tokenizer)
    _inject_standard_composer_context(data)

    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if _cfg_get(config, "use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                _cfg_get(_cfg_get(config, "pf_ppo", None), "reweight_method", None),
                _cfg_get(_cfg_get(config, "pf_ppo", None), "weight_pow", None),
            )
        return data

    if adv_estimator == AdvantageEstimator.GRPO or str(adv_estimator).strip().lower() == "grpo":
        advantages, returns = _compute_grpo_outcome_advantage_fp64(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        return data

    adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
    adv_kwargs: dict[str, Any] = {
        "token_level_rewards": data.batch["token_level_rewards"],
        "response_mask": data.batch["response_mask"],
        "index" : data.non_tensor_batch["uid"],
        "config": config,
    }
    adv_kwargs.update(_collect_adv_optional_kwargs(data))
    if metrics is not None and adv_estimator == "decoupled_grpo" and "gdpo_raw_length_reward" in data.batch:
        raw_length = data.batch["gdpo_raw_length_reward"].float()
        metrics["gdpo/raw_length_reward_mean"] = raw_length.mean().item()
        metrics["gdpo/length_exceed_ratio"] = (1 - raw_length).mean().item()
        adv_kwargs["gdpo_metrics"] = metrics
    
    # Optional explicitly passed variables for custom estimators like PVPO
    if "reference_rewards" in data.batch:
        adv_kwargs["reference_rewards"] = data.batch["reference_rewards"]
    elif "composer_reference_rewards" in data.batch:
        adv_kwargs["composer_reference_rewards"] = data.batch["composer_reference_rewards"]

    advantages, returns = adv_estimator_fn(**adv_kwargs)
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


@dataclass
class FlowRuntimeContext:
    """Mutable runtime context shared across flow plugins."""

    metrics: dict[str, Any] = field(default_factory=dict)


class FlowPlugin(ABC):
    """Minimal flow plugin protocol used by the trainer extension points.

    Three hooks cover every runtime extension we currently need:

    * ``configure``: one-shot setup at trainer init (capture tokenizer,
      validate prerequisites, etc.).
    * ``before_generate``: mutate / replace the rollout batch immediately
      before ``generate_sequences`` (e.g. Info-GRPO latent-seed injection).
    * ``before_compute_advantage``: mutate the post-rollout DataProto before
      advantages are computed (e.g. PVPO/GAPO reference-reward generation).
    """

    def configure(self, trainer: "ComposerRayPPOTrainer") -> None:
        return None

    def before_generate(self, trainer: "ComposerRayPPOTrainer", batch: Any) -> Any:
        return batch

    def before_compute_advantage(self, trainer: "ComposerRayPPOTrainer", data: Any) -> Any:
        return data


class PassThroughFlowPlugin(FlowPlugin):
    """No-op plugin used when a flow only affects runtime hooks in `fit()`."""


_FLOW_PLUGIN_REGISTRY: dict[str, type[FlowPlugin]] = {
    "default": PassThroughFlowPlugin,
}

# Lazy registration of plugins that import from this module to avoid circular imports.
def _register_builtin_flow_plugins() -> None:
    from .flow_plugins import InfoGRPOFlowPlugin, ReferenceRewardFlowPlugin

    _FLOW_PLUGIN_REGISTRY["info_grpo"] = InfoGRPOFlowPlugin
    for name in ("pvpo", "pvpo_grpo", "gapo", "gapo_grpo"):
        _FLOW_PLUGIN_REGISTRY[name] = ReferenceRewardFlowPlugin


_register_builtin_flow_plugins()

def _parse_flow_list(config: Any) -> list[str]:
    algorithm = _cfg_get(config, "algorithm", None)
    composer = _cfg_get(config, "composer", None)
    flow = _cfg_get(algorithm, "composer_flow", None)
    if flow is None:
        flow = _cfg_get(algorithm, "flow", None)
    if flow is None:
        flow = _cfg_get(composer, "composer_flow", None)
    if flow is None:
        flow = _cfg_get(composer, "flow", None)

    plugin_names = _cfg_get(algorithm, "composer_flow_plugins", None)
    if plugin_names is None:
        plugin_names = _cfg_get(algorithm, "flow_plugins", None)
    if plugin_names is None:
        plugin_names = _cfg_get(composer, "composer_flow_plugins", None)
    if plugin_names is None:
        plugin_names = _cfg_get(composer, "flow_plugins", None)

    parsed_plugins: list[str] = []
    if isinstance(plugin_names, str):
        parsed_plugins = [name.strip() for name in plugin_names.split(",") if name.strip()]
    elif plugin_names:
        parsed_plugins = [str(name) for name in plugin_names]

    if flow is None:
        flow = "default"
    flow = str(flow)
    if flow and flow not in parsed_plugins:
        parsed_plugins.insert(0, flow)

    if not parsed_plugins:
        parsed_plugins = ["default"]
    return parsed_plugins



class ComposerRayPPOTrainer(RayPPOTrainer):
    """Single custom trainer that extends VERL's RayPPOTrainer with flow plugins."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._inject_composer_config()
        self.composer_context = FlowRuntimeContext()
        self.composer_flow_plugins = self._build_flow_plugins()
        for plugin in self.composer_flow_plugins:
            plugin.configure(self)
        self._validate_supported_modes()

    def _inject_composer_config(self) -> None:
        """Store ``composer:`` YAML keys in a module-level global.

        veRL validates ``actor_rollout_ref.actor`` as ``FSDPActorConfig`` at
        startup, rejecting unknown keys.  We cannot merge composer-specific
        keys (clip_mode, agg_mode, regularizer, …) into the actor OmegaConf
        tree — doing so would break the dataclass conversion in FSDP workers.

        Instead we store them in the shared loss context, which the loss
        function reads via ``_config_get(config, key, default)``'s fallback.
        """
        composer_cfg = _cfg_get(self.config, "composer", None)
        if composer_cfg is None:
            return

        from .loss_context import set_composer_config

        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(composer_cfg):
                config_dict = OmegaConf.to_container(composer_cfg, resolve=True)
            else:
                config_dict = dict(composer_cfg) if not isinstance(composer_cfg, dict) else composer_cfg
        except ImportError:
            config_dict = dict(composer_cfg) if not isinstance(composer_cfg, dict) else composer_cfg

        set_composer_config(config_dict)

        # Also store the raw dict so we can explicitly pass it via the DataBatch
        # metadata. Ray workers do not reliably inherit environment variables after
        # initialization, so we push it physically with the data.
        self.composer_config_dict = config_dict
        try:
            os.environ["GRPO_COMPOSER_CONFIG"] = json.dumps(config_dict)
        except Exception:
            pass

    def _build_flow_plugins(self) -> list[FlowPlugin]:
        flow_names = _parse_flow_list(self.config)
        plugins: list[FlowPlugin] = []
        for flow_name in flow_names:
            cls = _FLOW_PLUGIN_REGISTRY.get(flow_name)
            if cls is None:
                raise ValueError(
                    f"Unknown composer flow plugin '{flow_name}'. "
                    f"Available: {sorted(_FLOW_PLUGIN_REGISTRY.keys())}"
                )
            plugins.append(cls())
        return plugins

    def _validate_supported_modes(self) -> None:
        self._enforce_balance_batch_disabled()
        self._validate_grouped_rollout_config_static()

    def _enforce_balance_batch_disabled(self) -> None:
        # veRL's balance_batch reshuffles rows and breaks GRPO/PVPO grouping guarantees.
        if hasattr(self.config, "trainer") and getattr(self.config.trainer, "balance_batch", False):
            import logging
            logging.getLogger(__name__).warning(
                "[grpo_composer] FORCIBLY DISABLING trainer.balance_batch. "
                "Shuffling breaks grouped rollouts and can invalidate PVPO/GRPO advantages."
            )
            self.config.trainer.balance_batch = False

    def _grouped_rollout_required(self) -> bool:
        composer_cfg = getattr(self, "composer_config_dict", {})
        regularizer = str(_cfg_get(composer_cfg, "regularizer", "none")).lower()
        agg_mode = str(_cfg_get(composer_cfg, "agg_mode", "token_mean")).lower()
        flow = str(_cfg_get(composer_cfg, "composer_flow", _cfg_get(composer_cfg, "flow", "default"))).lower()
        return regularizer in {"preference", "mutual_info"} or agg_mode in {"difficulty_weighted", "group_learnable"} or flow == "info_grpo"

    def _rollout_n(self) -> int:
        rollout_n = _cfg_get_nested(self.config, ("actor_rollout_ref", "rollout", "n"), 1)
        try:
            rollout_n = int(rollout_n)
        except Exception as exc:
            raise ValueError(f"actor_rollout_ref.rollout.n must be an integer, got {rollout_n!r}") from exc
        if rollout_n <= 0:
            raise ValueError(f"actor_rollout_ref.rollout.n must be positive, got {rollout_n}")
        return rollout_n

    def _validate_grouped_rollout_config_static(self) -> None:
        if not self._grouped_rollout_required():
            return

        actor_cfg = self.config.actor_rollout_ref.actor
        rollout_n = self._rollout_n()
        errors: list[str] = []
        composer_cfg = getattr(self, "composer_config_dict", {})
        regularizer = str(_cfg_get(composer_cfg, "regularizer", "none")).lower()
        agg_mode = str(_cfg_get(composer_cfg, "agg_mode", "token_mean")).lower()
        flow = str(_cfg_get(composer_cfg, "composer_flow", _cfg_get(composer_cfg, "flow", "default"))).lower()
        if regularizer == "mutual_info" or flow == "info_grpo":
            grouped_label = "Info-GRPO"
        elif agg_mode == "group_learnable":
            grouped_label = "λ-GRPO"
        else:
            grouped_label = "grouped rollout"

        if (regularizer == "mutual_info" or flow == "info_grpo") and rollout_n % 2 != 0:
            errors.append("Info-GRPO requires actor_rollout_ref.rollout.n to be even: total original + augmented trajectories")

        if bool(_cfg_get(actor_cfg, "use_dynamic_bsz", False)):
            errors.append(f"actor.use_dynamic_bsz must be false for {grouped_label} updates")
        if bool(_cfg_get(actor_cfg, "shuffle", False)):
            errors.append(f"actor.shuffle must be false for {grouped_label} updates")

        deprecated_micro = _cfg_get(actor_cfg, "ppo_micro_batch_size", None)
        micro = _cfg_get(actor_cfg, "ppo_micro_batch_size_per_gpu", None)
        if deprecated_micro is not None and micro is None:
            errors.append(
                "actor.ppo_micro_batch_size is ambiguous after distributed normalization; "
                "set actor.ppo_micro_batch_size_per_gpu explicitly"
            )
        if micro is None:
            errors.append(f"actor.ppo_micro_batch_size_per_gpu must be set for {grouped_label} updates")
        else:
            try:
                micro = int(micro)
                if micro < rollout_n:
                    errors.append(
                        "actor.ppo_micro_batch_size_per_gpu must be >= rollout.n "
                        f"({micro} < {rollout_n})"
                    )
                if micro % rollout_n != 0:
                    errors.append(
                        "actor.ppo_micro_batch_size_per_gpu must be a multiple of rollout.n "
                        f"({micro} % {rollout_n} != 0)"
                    )
            except Exception as exc:
                errors.append(f"actor.ppo_micro_batch_size_per_gpu must be an integer, got {micro!r}: {exc}")

        if errors:
            raise ValueError("Grouped rollout config validation failed:\n- " + "\n- ".join(errors))

    def _actor_dp_size(self) -> Optional[int]:
        worker_group = getattr(self, "actor_rollout_wg", None)
        if worker_group is None:
            return None

        mapping = None
        dispatch_info = getattr(worker_group, "_dispatch_info", None)
        if isinstance(dispatch_info, dict):
            mapping = dispatch_info.get("actor")

        if mapping is None:
            query = getattr(worker_group, "_query_dispatch_info", None)
            if callable(query):
                try:
                    mapping = query("actor")
                    if isinstance(dispatch_info, dict):
                        dispatch_info["actor"] = mapping
                except Exception:
                    mapping = None

        if mapping is not None:
            try:
                values = [int(value) for value in mapping]
                if values:
                    return max(values) + 1
            except Exception:
                pass

        world_size = getattr(worker_group, "world_size", None)
        if world_size is None:
            return None
        try:
            return int(world_size)
        except Exception:
            return None

    def _validate_grouped_rollout_batch(self, batch_size: int | None, uid: Any, errors: list[str]) -> None:
        if not self._grouped_rollout_required() or batch_size is None:
            return

        rollout_n = self._rollout_n()
        if uid is None:
            errors.append("uid is required for grouped rollout updates")
            return

        if isinstance(uid, torch.Tensor):
            uid_arr = uid.detach().cpu().numpy()
        else:
            uid_arr = np.asarray(uid)
        if uid_arr.ndim != 1 or uid_arr.shape[0] != batch_size:
            errors.append(f"uid must be shape [B={batch_size}], got {tuple(uid_arr.shape)}")
            return

        uid_counts: dict[Any, int] = defaultdict(int)
        for key in uid_arr.tolist():
            uid_counts[key] += 1
        bad_counts = sorted({int(count) for count in uid_counts.values() if int(count) != rollout_n})
        if bad_counts:
            errors.append(
                "each uid must appear exactly rollout.n times before actor dispatch; "
                f"expected {rollout_n}, got counts {bad_counts}"
            )

        if batch_size % rollout_n != 0:
            errors.append(f"actor update batch size B={batch_size} must be divisible by rollout.n={rollout_n}")

        actor_dp_size = self._actor_dp_size()
        if actor_dp_size is not None and actor_dp_size > 0:
            if batch_size % actor_dp_size != 0:
                errors.append(
                    f"actor update batch size B={batch_size} must be divisible by actor DP size {actor_dp_size}"
                )
            else:
                local_rows = batch_size // actor_dp_size
                if local_rows % rollout_n != 0:
                    errors.append(
                        "each actor DP worker must receive complete rollout groups: "
                        f"local rows {local_rows} is not divisible by rollout.n={rollout_n}"
                    )

            actor_cfg = self.config.actor_rollout_ref.actor
            mini = _cfg_get(actor_cfg, "ppo_mini_batch_size", None)
            if mini is not None:
                try:
                    mini = int(mini)
                    normalized_mini = (mini * rollout_n) // actor_dp_size
                    if (mini * rollout_n) % actor_dp_size != 0:
                        errors.append(
                            "normalized actor.ppo_mini_batch_size would be truncated by actor DP size: "
                            f"{mini} * {rollout_n} is not divisible by {actor_dp_size}"
                        )
                    elif normalized_mini % rollout_n != 0:
                        errors.append(
                            "normalized actor.ppo_mini_batch_size must be a multiple of rollout.n: "
                            f"{normalized_mini} % {rollout_n} != 0"
                        )
                except Exception as exc:
                    errors.append(f"actor.ppo_mini_batch_size must be an integer, got {mini!r}: {exc}")

    def _validate_actor_batch_contract(self, batch: Any) -> None:
        """Fail-fast validation before veRL microbatch update begins."""
        errors: list[str] = []

        response_mask = _maybe_get(batch, "response_mask")
        if not isinstance(response_mask, torch.Tensor):
            errors.append(f"`response_mask` must be torch.Tensor, got {_shape_debug(response_mask)}")
            response_shape = None
            batch_size = None
        elif response_mask.ndim != 2:
            errors.append(f"`response_mask` must be 2D [B,T], got {_shape_debug(response_mask)}")
            response_shape = tuple(response_mask.shape)
            batch_size = response_mask.shape[0]
        else:
            response_shape = tuple(response_mask.shape)
            batch_size = response_mask.shape[0]

        token_level_rewards = _maybe_get(batch, "token_level_rewards")
        if not isinstance(token_level_rewards, torch.Tensor):
            errors.append(f"`token_level_rewards` must be torch.Tensor, got {_shape_debug(token_level_rewards)}")
        elif token_level_rewards.ndim != 2:
            errors.append(f"`token_level_rewards` must be 2D [B,T], got {_shape_debug(token_level_rewards)}")
        elif response_shape is not None and tuple(token_level_rewards.shape) != response_shape:
            errors.append(
                "`token_level_rewards` must match `response_mask` shape, got "
                f"{_shape_debug(token_level_rewards)} vs {_shape_debug(response_mask)}"
            )

        advantages = _maybe_get(batch, "advantages")
        if not isinstance(advantages, torch.Tensor):
            errors.append(f"`advantages` must be torch.Tensor before actor update, got {_shape_debug(advantages)}")
        elif advantages.ndim != 2:
            errors.append(f"`advantages` must be 2D [B,T], got {_shape_debug(advantages)}")
        elif response_shape is not None and tuple(advantages.shape) != response_shape:
            errors.append(
                "`advantages` must match `response_mask` shape, got "
                f"{_shape_debug(advantages)} vs {_shape_debug(response_mask)}"
            )

        uid = _maybe_get(batch, "uid")
        if uid is not None and batch_size is not None:
            uid_len = None
            if isinstance(uid, torch.Tensor):
                if uid.ndim == 1:
                    uid_len = uid.shape[0]
            elif isinstance(uid, np.ndarray):
                if uid.ndim == 1:
                    uid_len = uid.shape[0]
            elif isinstance(uid, (list, tuple)):
                uid_len = len(uid)
            if uid_len is not None and uid_len != batch_size:
                errors.append(f"`uid` length must match batch B={batch_size}, got {uid_len}")

        composer_cfg = getattr(self, "composer_config_dict", {})
        agg_mode = _cfg_get(composer_cfg, "agg_mode", "token_mean")
        if agg_mode == "difficulty_weighted" and batch_size is not None:
            if uid is None:
                errors.append("`uid` is required for agg_mode=difficulty_weighted")

        self._validate_grouped_rollout_batch(batch_size, uid, errors)

        if errors:
            raise ValueError(
                "Composer preflight validation failed before actor update:\n- "
                + "\n- ".join(errors)
            )

        if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
            seq_rewards = _maybe_get(batch, "composer_sequence_rewards")
            print(
                "[composer-debug] Pre-update batch contract OK: "
                f"response_mask={_shape_debug(response_mask)}, "
                f"token_level_rewards={_shape_debug(token_level_rewards)}, "
                f"advantages={_shape_debug(advantages)}, "
                f"composer_sequence_rewards={_shape_debug(seq_rewards)}"
            )

    def fit(self) -> None:
        """Override fit to guarantee compute_advantage patching within the execution loop."""
        from verl.utils.tracking import Tracking as _UpstreamTracking

        composer_cfg = getattr(self, "composer_config_dict", {})
        ranker = build_ranker(composer_cfg)
        default_local_dir = str(_cfg_get_nested(self.config, ("trainer", "default_local_dir"), "/checkpoints"))
        csv_path = str(Path(default_local_dir) / "metrics" / "training_metrics.csv")

        try:
            # Re-assert before entering veRL fit loop in case another component toggled it.
            self._enforce_balance_batch_disabled()
            print(f"[grpo_composer] Step metrics CSV path: {csv_path}")

            # Always persist scalar step metrics into CSV. Instantiating directly
            # avoids mutating verl module globals: we control the symbol name
            # used below because we own fit().
            from omegaconf import OmegaConf

            from .hf_checkpoint_sync import (
                prepare_hf_resume_before_fit,
                resolve_hf_sync_settings,
                upload_checkpoint_to_hf,
            )

            hf_sync_settings = resolve_hf_sync_settings(self.config, composer_cfg)
            hf_resume_state = prepare_hf_resume_before_fit(
                hf_sync_settings,
                default_local_dir=default_local_dir,
                csv_path=csv_path,
                total_training_steps=self.total_training_steps,
            )
            if hf_resume_state.completed and not self.config.trainer.get("val_only", False):
                print(
                    f"[grpo_composer][hf-sync] Skipping training: {hf_resume_state.repo_id} "
                    f"is already finished at step {hf_resume_state.global_steps}/{self.total_training_steps}."
                )
                return

            TrackingCls = _build_tracking_with_csv_fallback(
                _UpstreamTracking,
                csv_path,
                resume_up_to_step=hf_resume_state.global_steps if hf_resume_state.found else None,
            )
            logger = TrackingCls(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True),
            )

            self.global_steps = 0

            # load checkpoint before doing anything
            self._load_checkpoint()
            resumed_step = int(self.global_steps)
            if (
                hf_resume_state.staged_step_dir is not None
                and hf_sync_settings.delete_local_after_upload
                and hf_resume_state.staged_step_dir.is_dir()
            ):
                import shutil as _shutil

                _shutil.rmtree(hf_resume_state.staged_step_dir, ignore_errors=True)
                _latest_txt = Path(default_local_dir) / "latest_checkpointed_iteration.txt"
                if _latest_txt.is_file():
                    _latest_txt.unlink()

            if (
                resumed_step >= self.total_training_steps
                and self.total_training_steps > 0
                and not self.config.trainer.get("val_only", False)
            ):
                print(
                    f"[grpo_composer] Checkpoint already at final step {resumed_step}/{self.total_training_steps}; nothing left to train."
                )
                return

            # perform validation before training (only at step 0, or when val_only=True)
            # currently, we only support validation using the reward_function.
            if (
                self.val_reward_fn is not None
                and self.config.trainer.get("val_before_train", True)
                and (resumed_step == 0 or self.config.trainer.get("val_only", False))
            ):
                val_metrics = self._validate()
                assert val_metrics, f"{val_metrics=}"
                pprint(f"Initial validation metrics: {val_metrics}")
                logger.log(data=val_metrics, step=self.global_steps)
                if self.config.trainer.get("val_only", False):
                    return

            if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
                rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
                rollout_skip.wrap_generate_sequences()

            # add tqdm
            progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

            # we start from step 1 (or resumed_step + 1)
            self.global_steps += 1
            last_val_metrics = None
            self.max_steps_duration = 0

            prev_step_profile = False
            curr_step_profile = (
                self.global_steps in self.config.global_profiler.steps
                if self.config.global_profiler.steps is not None
                else False
            )
            next_step_profile = False
            timing_raw = defaultdict(float)
            batch = None
            num_prompt_in_batch = 0
            num_gen_batches = 0
            lead_batches: list[torch.Tensor] = []

            steps_per_epoch = max(1, len(self.train_dataloader))
            start_epoch = 0 if resumed_step <= 0 else (resumed_step - 1) // steps_per_epoch

            epoch_limit = self.config.trainer.total_epochs
            filtered_budget = _cfg_get_nested(self.config, ("algorithm", "filter_groups", "enable"), False) and (
                composer_cfg.get("agg_mode") == "difficulty_weighted"
                or self.config.algorithm.adv_estimator == "decoupled_grpo"
                or self.config.algorithm.filter_groups.get("metric") == "lead_rewards"
            )
            if filtered_budget:
                # Each update can consume multiple raw batches, including across
                # epoch boundaries. Reserve enough passes even after a mid-epoch resume.
                cap = int(self.config.algorithm.filter_groups.max_num_gen_batches)
                if cap <= 0:
                    raise ValueError("Filtered DARO/GDPO/LEAD requires a positive max_num_gen_batches retry budget")
                remaining = self.total_training_steps - resumed_step
                epoch_limit = start_epoch + 1 + (remaining * cap + steps_per_epoch - 1) // steps_per_epoch

            for epoch in range(start_epoch, epoch_limit):
                for batch_dict in self.train_dataloader:
                    metrics = {}

                    with marked_timer("start_profile", timing_raw):
                        self._start_profiling(
                            not prev_step_profile and curr_step_profile
                            if self.config.global_profiler.profile_continuous_steps
                            else curr_step_profile
                        )
                    rollout_n = int(self.config.actor_rollout_ref.rollout.n)
                    prompt_bsz = int(_cfg_get_nested(self.config, ("data", "train_batch_size"), 0) or 0)
                    filter_groups_enabled = bool(_cfg_get_nested(self.config, ("algorithm", "filter_groups", "enable"), False))
                    filter_metric_name = str(_cfg_get_nested(self.config, ("algorithm", "filter_groups", "metric"), "seq_reward"))
                    max_num_gen_batches = int(
                        _cfg_get_nested(self.config, ("algorithm", "filter_groups", "max_num_gen_batches"), 0) or 0
                    )
                    reward_extra_infos_dict: dict[str, list] = {}
                    new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                    num_gen_batches += 1
                    if prompt_bsz <= 0:
                        prompt_bsz = int(len(new_batch.batch))
                    _dapo_debug(
                        self.config,
                        "step="
                        + str(self.global_steps)
                        + f" gen_batch={num_gen_batches} filter_enabled={filter_groups_enabled} "
                        + f"metric={filter_metric_name} prompt_bsz={prompt_bsz} rollout_n={rollout_n}",
                    )

                    is_last_step = self.global_steps >= self.total_training_steps
                    with marked_timer("step", timing_raw):
                        # add uid to batch
                        new_batch.non_tensor_batch["uid"] = np.array(
                            [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                        )

                        gen_batch = self._get_gen_batch(new_batch)

                        # pass global_steps to trace
                        gen_batch.meta_info["global_steps"] = self.global_steps
                        gen_batch_output = gen_batch.repeat(repeat_times=rollout_n, interleave=True)
                        gen_batch_output.meta_info["rollout_n"] = rollout_n

                        # generate a batch
                        with marked_timer("gen", timing_raw, color="red"):
                            for plugin in self.composer_flow_plugins:
                                gen_batch_output = plugin.before_generate(self, gen_batch_output)
                            if not self.async_rollout_mode:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)
                            else:
                                gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)

                            timing_raw.update(gen_batch_output.meta_info["timing"])
                            gen_batch_output.meta_info.pop("timing", None)

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            if self.reward_fn is None:
                                raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                            with marked_timer("gen_max", timing_raw, color="purple"):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info["do_sample"] = False
                                for plugin in self.composer_flow_plugins:
                                    gen_baseline_batch = plugin.before_generate(self, gen_baseline_batch)
                                if not self.async_rollout_mode:
                                    gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                                else:
                                    gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                                new_batch = new_batch.union(gen_baseline_output)
                                # compute reward model score on batch
                                rm_scores = None
                                if self.use_rm and "rm_scores" not in new_batch.batch.keys():
                                    rm_scores = self.rm_wg.compute_rm_score(new_batch)
                                    new_batch = new_batch.union(rm_scores)
                                reward_baseline_tensor, _ = compute_reward(new_batch, self.reward_fn)
                                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                keys_to_pop = set(gen_baseline_output.batch.keys())
                                if rm_scores is not None:
                                    keys_to_pop.update(rm_scores.batch.keys())
                                new_batch.pop(batch_keys=list(keys_to_pop))

                                new_batch.batch["reward_baselines"] = reward_baseline_tensor

                                del rm_scores, gen_baseline_batch, gen_baseline_output
                        # repeat to align with repeated responses in rollout
                        new_batch = new_batch.repeat(repeat_times=rollout_n, interleave=True)
                        new_batch = new_batch.union(gen_batch_output)

                        if "response_mask" not in new_batch.batch.keys():
                            new_batch.batch["response_mask"] = compute_response_mask(new_batch)
                        # Balance the number of valid tokens across DP ranks.
                        # NOTE: This usually changes the order of data in the `batch`,
                        # which won't affect the advantage calculation (since it's based on uid),
                        # but might affect the loss calculation (due to the change of mini-batching).
                        if self.config.trainer.balance_batch:
                            self._balance_batch(new_batch, metrics=metrics)

                        with marked_timer("reward", timing_raw, color="yellow"):
                            # compute reward model score
                            if self.use_rm and "rm_scores" not in new_batch.batch.keys():
                                reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                                new_batch = new_batch.union(reward_tensor)

                            if self.config.reward_model.launch_reward_fn_async:
                                reward_tensor, reward_extra_infos_dict = ray.get(
                                    compute_reward_async.remote(
                                        data=new_batch, config=self.config, tokenizer=self.tokenizer
                                    )
                                )
                            else:
                                reward_tensor, reward_extra_infos_dict = compute_reward(new_batch, self.reward_fn)

                            new_batch.batch["token_level_scores"] = reward_tensor

                            if reward_extra_infos_dict:
                                new_batch.non_tensor_batch.update(
                                    {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                                )

                            # compute rewards. apply_kl_penalty if available
                            if self.config.algorithm.use_kl_in_reward:
                                new_batch, kl_metrics = apply_kl_penalty(
                                    new_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                                )
                                metrics.update(
                                    kl_metrics
                                )  # TODO: This will be cleared if we use multiple generation batches
                            else:
                                new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                        if not filter_groups_enabled:
                            batch = new_batch
                            _dapo_debug(self.config, f"filter_disabled batch_ready traj={len(batch)}")
                        else:  # NOTE: When prompts after filtering is less than train batch size,
                            # we skip to the next generation batch
                            metric_name = filter_metric_name
                            if metric_name == "gdpo_rewards":
                                metric_vals = _gdpo_filter_values(new_batch, composer_cfg)
                            elif metric_name == "lead_rewards":
                                metric_vals, lead_stats = _lead_filter_values(new_batch, composer_cfg, rollout_n)
                                lead_batches.append(lead_stats)
                            elif metric_name == "seq_final_reward":
                                # Turn to numpy for easier filtering
                                new_batch.non_tensor_batch["seq_final_reward"] = (
                                    new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                                )
                            elif metric_name == "seq_reward":
                                new_batch.non_tensor_batch["seq_reward"] = (
                                    new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                                )
                            else:
                                raise ValueError(
                                    f"Unsupported algorithm.filter_groups.metric={metric_name!r}. "
                                    "Expected one of: seq_reward, seq_final_reward, gdpo_rewards, lead_rewards."
                                )
                            if metric_name in {"seq_reward", "seq_final_reward"}:
                                metric_vals = np.asarray(new_batch.non_tensor_batch[metric_name], dtype=float)
                            if metric_vals.size > 0:
                                _dapo_debug(
                                    self.config,
                                    f"metric={metric_name} traj={len(metric_vals)} "
                                    + f"mean={float(metric_vals.mean()):.6f} std={float(metric_vals.std()):.6f} "
                                    + f"min={float(metric_vals.min()):.6f} max={float(metric_vals.max()):.6f}",
                                )

                            uids = new_batch.non_tensor_batch["uid"]
                            kept_prompt_uids = _varying_prompt_uids(uids, metric_vals)
                            num_prompt_in_batch += len(kept_prompt_uids)

                            kept_traj_idxs = []
                            for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                                if traj_from_prompt_uid in kept_prompt_uids:
                                    kept_traj_idxs.append(idx)

                            pre_filter_traj = len(new_batch)
                            new_batch = new_batch[kept_traj_idxs]
                            batch = new_batch if batch is None else DataProto.concat([batch, new_batch])
                            _dapo_debug(
                                self.config,
                                f"kept_prompts={len(kept_prompt_uids)}/{len(set(uids))} "
                                + f"kept_traj={len(kept_traj_idxs)}/{pre_filter_traj} "
                                + f"accum_prompt={num_prompt_in_batch}/{prompt_bsz}",
                            )

                            if num_prompt_in_batch < prompt_bsz:
                                print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                                if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                    print(f"{num_gen_batches=}. Keep generating...")
                                    _dapo_debug(
                                        self.config,
                                        f"continue_sampling num_gen_batches={num_gen_batches} "
                                        + f"max_num_gen_batches={max_num_gen_batches}",
                                    )
                                    is_last_step = self.global_steps >= self.total_training_steps
                                    continue
                                else:
                                    raise ValueError(
                                        f"{num_gen_batches=} >= {max_num_gen_batches=}."
                                        + " Generated too many. Please check if your data are too difficult."
                                        + " Check the reward channels or increase the generation batch budget."
                                    )
                            else:
                                # Align the batch
                                traj_bsz = prompt_bsz * rollout_n
                                batch = batch[:traj_bsz]
                                reward_extra_infos_dict = {}
                                _dapo_debug(
                                    self.config,
                                    f"batch_aligned traj_bsz={traj_bsz} actual_traj={len(batch)} "
                                    + f"num_gen_batches={num_gen_batches}",
                                )

                        if batch is None:
                            raise RuntimeError("Batch construction failed after generation/filtering.")

                        # compute global_valid tokens
                        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                        # Operating Mode Selection:
                        # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                        # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                        #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                        if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                            from verl.trainer.ppo.rollout_corr_helper import apply_rollout_correction

                            apply_rollout_correction(
                                batch=batch,
                                rollout_corr_config=rollout_corr_config,
                                policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                            )
                        else:  # Recompute old_log_probs
                            with marked_timer("old_log_prob", timing_raw, color="blue"):
                                old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                                entropys = old_log_prob.batch["entropys"]
                                response_masks = batch.batch["response_mask"]
                                loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                                entropy_agg = agg_loss(
                                    loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode
                                )
                                old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                                metrics.update(old_log_prob_metrics)
                                old_log_prob.batch.pop("entropys")
                                batch = batch.union(old_log_prob)
                                if "rollout_log_probs" in batch.batch.keys():
                                    # TODO: we may want to add diff of probs too.
                                    from verl.utils.debug.metrics import calculate_debug_metrics

                                    metrics.update(calculate_debug_metrics(batch))

                        assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                        if self.use_reference_policy:
                            # compute reference log_prob
                            with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                                if not self.ref_in_actor:
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                else:
                                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                        # compute values
                        if self.use_critic:
                            with marked_timer("values", timing_raw, color="cyan"):
                                values = self.critic_wg.compute_values(batch)
                                batch = batch.union(values)

                        with marked_timer("adv", timing_raw, color="brown"):
                            if "token_level_scores" not in batch.batch:
                                raise ValueError(
                                    "token_level_scores missing before advantage computation."
                                )
                            if not self.config.algorithm.use_kl_in_reward and "token_level_rewards" not in batch.batch:
                                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                            # Compute rollout correction: IS weights, rejection sampling, and metrics
                            # Only runs in decoupled mode (computes once per batch using stable π_old)
                            # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                            if (
                                rollout_corr_config is not None
                                and "rollout_log_probs" in batch.batch
                                and not bypass_recomputing_logprobs  # Only in decoupled mode
                            ):
                                from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                                # Compute IS weights, apply rejection sampling, compute metrics
                                batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                                # IS and off-policy metrics already have rollout_corr/ prefix
                                metrics.update(is_metrics)

                            # compute advantages, executed on the driver process
                            norm_adv_by_std_in_grpo = self.config.algorithm.get(
                                "norm_adv_by_std_in_grpo", True
                            )  # GRPO adv normalization factor

                            # Reuse hidden_states already surfaced during old_log_prob recomputation;
                            # only run an extra forward pass when bypass_mode skipped compute_log_prob
                            # AND the active reward pipeline requires actor hidden states.
                            has_hidden = (
                                "hidden_states" in batch.batch and batch.batch["hidden_states"] is not None
                            )
                            if not has_hidden and _reward_pipeline_requires_hidden_states(self.config):
                                output = self.actor_rollout_wg.compute_log_prob(batch)
                                hidden_states = output.batch.get("hidden_states", None)
                                if hidden_states is not None:
                                    hidden_dp = DataProto.from_dict(
                                        tensors={
                                            "hidden_states": hidden_states,
                                            "response_hidden_states": hidden_states,
                                        }
                                    )
                                    batch = batch.union(hidden_dp)
                                else:
                                    raise ValueError(
                                        "Hidden states were not returned by actor_rollout_wg.compute_log_prob, "
                                        "but current reward pipeline requires them."
                                    )


                            for plugin in self.composer_flow_plugins:
                                batch = plugin.before_compute_advantage(self, batch)

                            advantage_config = self.config.algorithm
                            composer_cfg = getattr(self, "composer_config_dict", None)
                            if isinstance(composer_cfg, dict) and composer_cfg:
                                try:
                                    if OmegaConf.is_config(self.config.algorithm):
                                        algorithm_cfg = OmegaConf.to_container(self.config.algorithm, resolve=True)
                                    else:
                                        algorithm_cfg = dict(self.config.algorithm)
                                except Exception:
                                    algorithm_cfg = {}
                                if isinstance(algorithm_cfg, dict):
                                    advantage_config = {**composer_cfg, **algorithm_cfg}

                            batch = composer_compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                                config=advantage_config,
                                ranker=ranker,
                                tokenizer=self.tokenizer,
                                metrics=metrics,
                            )

                        # update critic
                        if self.use_critic:
                            with marked_timer("update_critic", timing_raw, color="pink"):
                                critic_output = self.critic_wg.update_critic(batch)
                            critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                            metrics.update(critic_output_metrics)

                        # implement critic warmup
                        if self.config.trainer.critic_warmup <= self.global_steps:
                            # update actor (inject composer_config + rollout_n and validate batch contract)
                            with marked_timer("update_actor", timing_raw, color="red"):
                                batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                                batch = self._inject_loss_context(batch)
                                self._validate_actor_batch_contract(batch)
                                actor_output = self.actor_rollout_wg.update_actor(batch)
                            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                            metrics.update(actor_output_metrics)

                        # Log rollout generations if enabled
                        rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                        if rollout_data_dir:
                            self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with marked_timer("testing", timing_raw, color="green"):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                    esi_close_to_expiration = should_save_ckpt_esi(
                        max_steps_duration=self.max_steps_duration,
                        redundant_time=self.config.trainer.esi_redundant_time,
                    )
                    # Check if the conditions for saving a checkpoint are met.
                    # The conditions include a mandatory condition (1) and
                    # one of the following optional conditions (2/3/4):
                    # 1. The save frequency is set to a positive value.
                    # 2. It's the last training step.
                    # 3. The current step number is a multiple of the save frequency.
                    # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                    saved_ckpt_folder: str | None = None
                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                    ):
                        if esi_close_to_expiration:
                            print("Force saving checkpoint: ESI instance expiration approaching.")
                        with marked_timer("save_checkpoint", timing_raw, color="green"):
                            self._save_checkpoint()
                        saved_ckpt_folder = os.path.join(
                            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
                        )

                    with marked_timer("stop_profile", timing_raw):
                        next_step_profile = (
                            self.global_steps + 1 in self.config.global_profiler.steps
                            if self.config.global_profiler.steps is not None
                            else False
                        )
                        self._stop_profiling(
                            curr_step_profile and not next_step_profile
                            if self.config.global_profiler.profile_continuous_steps
                            else curr_step_profile
                        )
                        prev_step_profile = curr_step_profile
                        curr_step_profile = next_step_profile

                    steps_duration = timing_raw["step"]
                    self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                    # training metrics
                    metrics.update(
                        {
                            "training/global_step": self.global_steps,
                            "training/epoch": epoch,
                        }
                    )
                    # collect metrics
                    metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                    # TODO: implement actual tflpo and theoretical tflpo
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                    metrics["train/num_gen_batches"] = num_gen_batches
                    if lead_batches:
                        metrics.update(_lead_metrics(lead_batches, composer_cfg))
                        lead_batches.clear()
                    _dapo_debug(
                        self.config,
                        f"step_complete step={self.global_steps} train/num_gen_batches={num_gen_batches}",
                    )
                    # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                    # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                    if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                        self.train_dataloader.sampler.update(batch=batch)

                    # TODO: make a canonical logger that supports various backend
                    logger.log(data=metrics, step=self.global_steps)

                    if saved_ckpt_folder is not None and hf_sync_settings.enabled:
                        upload_checkpoint_to_hf(
                            hf_sync_settings,
                            local_global_step_folder=saved_ckpt_folder,
                            csv_path=csv_path,
                            global_steps=self.global_steps,
                            total_training_steps=self.total_training_steps,
                            completed=is_last_step,
                            latest_metrics=metrics,
                        )

                    progress_bar.update(1)
                    self.global_steps += 1

                    if (
                        hasattr(self.config.actor_rollout_ref.actor, "profiler")
                        and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                    ):
                        self.actor_rollout_wg.dump_memory_snapshot(
                            tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                        )

                    if is_last_step:
                        pprint(f"Final validation metrics: {last_val_metrics}")
                        progress_bar.close()
                        return

                    # this is experimental and may be changed/removed in the future
                    # in favor of a general-purpose data buffer pool
                    if hasattr(self.train_dataset, "on_batch_end"):
                        # The dataset may be changed after each training batch
                        self.train_dataset.on_batch_end(batch=batch)

                    timing_raw = defaultdict(float)
                    batch = None
                    num_prompt_in_batch = 0
                    num_gen_batches = 0

            if filtered_budget:
                raise RuntimeError("Filtered training exhausted the dataloader before reaching the step target")

        finally:
            # No module globals to restore: we instantiate Tracking directly
            # via _build_tracking_with_csv_fallback above instead of swapping
            # verl.trainer.ppo.ray_trainer.Tracking / verl.utils.tracking.Tracking.
            pass

    def _inject_loss_context(self, batch: Any) -> Any:
        _inject_standard_composer_context(batch)
        if hasattr(self, "composer_config_dict"):
            composer_cfg = dict(self.composer_config_dict)
            meta_info = getattr(batch, "meta_info", None)

            if meta_info is None:
                try:
                    batch.meta_info = {}
                    meta_info = batch.meta_info
                except Exception:
                    meta_info = None

            injected = False
            if isinstance(meta_info, dict):
                meta_info["composer_config"] = composer_cfg
                meta_info["composer_config_json"] = json.dumps(composer_cfg)
                # Primitive backup keys for paths that strip nested dict payloads.
                for k in ("clip_mode", "agg_mode", "regularizer", "reg_coef"):
                    if k in composer_cfg:
                        meta_info[f"composer_{k}"] = composer_cfg[k]
                # Inject rollout_n so the worker can reconstruct uid grouping.
                try:
                    _rollout_n = self.config.actor_rollout_ref.rollout.n
                    meta_info["rollout_n"] = int(_rollout_n)
                except Exception:
                    pass
                injected = True
            else:
                try:
                    meta_info["composer_config"] = composer_cfg
                    meta_info["composer_config_json"] = json.dumps(composer_cfg)
                    for k in ("clip_mode", "agg_mode", "regularizer", "reg_coef"):
                        if k in composer_cfg:
                            meta_info[f"composer_{k}"] = composer_cfg[k]
                    try:
                        _rollout_n = self.config.actor_rollout_ref.rollout.n
                        meta_info["rollout_n"] = int(_rollout_n)
                    except Exception:
                        pass
                    injected = True
                except Exception:
                    try:
                        batch.meta_info = dict(meta_info) if meta_info is not None else {}
                        batch.meta_info["composer_config"] = composer_cfg
                        batch.meta_info["composer_config_json"] = json.dumps(composer_cfg)
                        for k in ("clip_mode", "agg_mode", "regularizer", "reg_coef"):
                            if k in composer_cfg:
                                batch.meta_info[f"composer_{k}"] = composer_cfg[k]
                        try:
                            _rollout_n = self.config.actor_rollout_ref.rollout.n
                            batch.meta_info["rollout_n"] = int(_rollout_n)
                        except Exception:
                            pass
                        injected = True
                    except Exception:
                        injected = False

            if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
                keys = []
                current_meta = getattr(batch, "meta_info", None)
                if isinstance(current_meta, dict):
                    keys = list(current_meta.keys())
                print(
                    f"[composer-debug] Inject composer_config into batch.meta_info: "
                    f"success={injected}, meta_info_type={type(current_meta)}, meta_info_keys={keys}"
                )

        return batch

    def _update_actor(self, batch):  # type: ignore[override]
        batch = self._inject_loss_context(batch)
        self._validate_actor_batch_contract(batch)
        return super()._update_actor(batch)
