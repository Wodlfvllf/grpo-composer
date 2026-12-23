"""Composer regularizer registry."""

from __future__ import annotations

import os

import torch

from grpo_composer.core.regularizers.kl_divergence import (
    KLDivergenceRegularizer,
    WeightedKLDivergenceRegularizer,
)
from grpo_composer.core.regularizers.log_weight import LogWeightRegularizer
from grpo_composer.core.regularizers.mutual_information import MutualInformationRegularizer
from grpo_composer.core.regularizers.preference import PreferenceRegularizer

from .loss_context import (
    config_get as _config_get,
)
from .loss_context import (
    config_get_context as _config_get_context,
)
from .utils import (
    _as_tensor,
    _compute_tr_token_weights,
    _shape_debug,
    _to_bool_flag,
    _validate_tensor_shape,
)


def _resolve_ref_log_prob(
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    config,
    kwargs: dict,
    *,
    regularizer_name: str,
) -> torch.Tensor:
    ref_log_prob = kwargs.get("ref_log_probs")
    if ref_log_prob is None:
        ref_log_prob = kwargs.get("ref_log_prob")
    if ref_log_prob is None:
        ref_log_prob = kwargs.get("composer_ref_log_probs")

    if ref_log_prob is None:
        allow_fallback = _to_bool_flag(
            _config_get(config, "allow_old_log_prob_kl_fallback", False),
            default=False,
        )
        if allow_fallback:
            return old_log_prob
        raise ValueError(
            f"regularizer={regularizer_name!r} requires reference log probabilities (`ref_log_prob`), "
            "but none were found in the actor batch. Launch via ComposerTaskRunner (which auto-enables "
            "Role.RefPolicy for KL/preference regularizers) or set `actor_rollout_ref.actor.use_kl_loss=true` "
            "(with `kl_loss_coef=0.0`). To intentionally regularize against `old_log_prob`, set "
            "`composer.allow_old_log_prob_kl_fallback=true`."
        )

    ref_log_prob = _as_tensor(ref_log_prob, name="ref_log_probs", device=log_prob.device)
    _validate_tensor_shape(ref_log_prob, ndim=(2,), first_dim=log_prob.shape[0], name="ref_log_probs")
    if ref_log_prob.shape != log_prob.shape:
        raise ValueError(
            f"ref_log_probs shape must match log_prob shape, got {ref_log_prob.shape} vs {log_prob.shape}"
        )
    return ref_log_prob


def _resolve_kl_agg_mode(config, *, default: str) -> str:
    explicit = _config_get(config, "kl_agg_mode", None)
    if explicit is not None:
        return str(explicit)
    agg_mode = str(_config_get(config, "agg_mode", default)).strip().lower()
    if agg_mode in {"global_token", "verl_token_mean", "group_learnable", "weighted_token"}:
        return "global_token"
    if agg_mode in {"token_sum", "verl_seq_mean_token_sum"}:
        return "token_sum"
    return default


# ---------------------------------------------------------------------------
# Regularizer registry
# ---------------------------------------------------------------------------


def reg_none(log_prob, old_log_prob, response_mask, config, **kwargs):
    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print("⚖️  [DEBUG] Regularizer: None (DAPO style, returning 0.0)")
    return torch.tensor(0.0, device=log_prob.device)


def reg_kl(log_prob, old_log_prob, response_mask, config, **kwargs):
    ref_log_prob = _resolve_ref_log_prob(
        log_prob, old_log_prob, config, kwargs, regularizer_name="kl"
    )
    kl_type = str(_config_get(config, "kl_type", "low_var_kl"))
    kl_agg_mode = _resolve_kl_agg_mode(config, default="token_mean")
    regularizer = KLDivergenceRegularizer(kl_type=kl_type, agg_mode=kl_agg_mode)
    dummy_rewards = torch.zeros(log_prob.shape[0], device=log_prob.device)
    return regularizer.compute_regularization(
        log_probs=log_prob,
        ref_log_probs=ref_log_prob,
        mask=response_mask,
        rewards=dummy_rewards,
    )


def reg_weighted_kl(log_prob, old_log_prob, response_mask, config, **kwargs):
    ref_log_prob = _resolve_ref_log_prob(
        log_prob, old_log_prob, config, kwargs, regularizer_name="weighted_kl"
    )
    kl_agg_mode = str(_config_get(config, "kl_agg_mode", "global_token"))
    regularizer = WeightedKLDivergenceRegularizer(agg_mode=kl_agg_mode)

    weights = kwargs.get("tr_token_weights")
    if weights is not None:
        weights = _as_tensor(weights, name="tr_token_weights", device=log_prob.device)
        _validate_tensor_shape(weights, ndim=(2,), first_dim=log_prob.shape[0], name="tr_token_weights")
        if weights.shape != log_prob.shape:
            raise ValueError(
                f"tr_token_weights shape must match log_prob shape, got {weights.shape} vs {log_prob.shape}"
            )
    else:
        weights = _compute_tr_token_weights(log_prob, config)
    dummy_rewards = torch.zeros(log_prob.shape[0], device=log_prob.device)
    return regularizer.compute_regularization(
        log_probs=log_prob,
        ref_log_probs=ref_log_prob,
        mask=response_mask,
        rewards=dummy_rewards,
        weights=weights,
    )


def reg_preference(log_prob, old_log_prob, response_mask, config, **kwargs):
    beta_dpo = _config_get(config, "beta_dpo", 0.1)
    delta_reward = _config_get(config, "delta_reward", 0.0)
    regularizer = PreferenceRegularizer(beta_dpo=beta_dpo, delta_reward=delta_reward)

    rewards = kwargs.get("sequence_rewards")
    if rewards is None:
        rewards = kwargs.get("composer_sequence_rewards")
    if rewards is None:
        rewards = _config_get_context(config, "_composer_rewards", None)

    if rewards is None:
        raise ValueError(
            "regularizer='preference' requires sequence rewards. "
            "Provide one of: sequence_rewards, composer_sequence_rewards, or config._composer_rewards."
        )

    rewards = _as_tensor(rewards, name="sequence_rewards", device=log_prob.device)
    _validate_tensor_shape(rewards, ndim=(1,), first_dim=log_prob.shape[0], name="sequence_rewards")
    ref_log_prob = kwargs.get("ref_log_probs")
    if ref_log_prob is None:
        ref_log_prob = kwargs.get("ref_log_prob")
    if ref_log_prob is None:
        ref_log_prob = kwargs.get("composer_ref_log_probs")
    if ref_log_prob is None:
        raise ValueError(
            "regularizer='preference' requires reference log probabilities. Provide one of: ref_log_probs, ref_log_prob, or composer_ref_log_probs."
        )
    ref_log_prob = _as_tensor(ref_log_prob, name="ref_log_probs", device=log_prob.device)
    _validate_tensor_shape(ref_log_prob, ndim=(2,), first_dim=log_prob.shape[0], name="ref_log_probs")
    if ref_log_prob.shape != log_prob.shape:
        raise ValueError(
            f"ref_log_probs shape must match log_prob shape, got {ref_log_prob.shape} vs {log_prob.shape}"
        )

    uid = kwargs.get("uid")
    if uid is None:
        uid = kwargs.get("composer_uid")
    if uid is None:
        raise ValueError(
            "regularizer='preference' requires uid so AMIR preference pairs are constructed within each prompt group."
        )

    rollout_n = kwargs.get("rollout_n")
    if rollout_n is None:
        rollout_n = kwargs.get("n")

    return regularizer.compute_regularization(
        log_probs=log_prob,
        ref_log_probs=ref_log_prob,
        rewards=rewards,
        mask=response_mask,
        uid=uid,
        rollout_n=rollout_n,
    )


def reg_mutual_info(log_prob, old_log_prob, response_mask, config, **kwargs):
    if _config_get(config, "composer_flow", "") != "info_grpo":
        raise ValueError("regularizer='mutual_info' requires composer_flow='info_grpo'.")

    rollout_n = int(kwargs.get("rollout_n", kwargs.get("n", 8)))
    if rollout_n <= 1 or rollout_n % 2 != 0:
        raise ValueError(
            "regularizer='mutual_info' requires even rollout.n > 1: "
            f"total original + augmented trajectories, got {rollout_n}"
        )
    rows, tokens = log_prob.shape
    if rows % rollout_n != 0:
        raise ValueError(
            f"Microbatch size ({rows}) must be cleanly divisible by rollout.n ({rollout_n}) "
            "for dynamic Info-GRPO mutual info splitting."
        )

    entropy = kwargs.get("entropy")
    if not isinstance(entropy, torch.Tensor) or entropy.shape != log_prob.shape:
        raise ValueError(
            "regularizer='mutual_info' requires full-vocabulary categorical entropy "
            f"matching log_prob shape {tuple(log_prob.shape)}, got {_shape_debug(entropy)}."
        )

    # Keep the prompt dimension separate: Eq. 2 sums both remaining axes per branch.
    shape = (rows // rollout_n, rollout_n, tokens)
    mask_ori, mask_aug = response_mask.reshape(shape).chunk(2, dim=1)
    entropy_ori, entropy_aug = entropy.reshape(shape).chunk(2, dim=1)
    regularizer = MutualInformationRegularizer(
        alpha=float(_config_get(config, "info_alpha", 0.5)),
        detach_ori_entropy=_to_bool_flag(_config_get(config, "info_detach_ori_entropy", False)),
    )
    return regularizer.compute_regularization(
        log_probs=log_prob.reshape(shape)[:, : rollout_n // 2],
        ref_log_probs=old_log_prob.reshape(shape)[:, : rollout_n // 2],
        mask=mask_ori,
        mask_aug=mask_aug,
        entropy=entropy_ori,
        entropy_aug=entropy_aug,
        return_metrics=True,
    )


def reg_log_weight(log_prob, old_log_prob, response_mask, config, **kwargs):
    weights = kwargs.get("difficulty_weights")
    if weights is None:
        weights = kwargs.get("composer_difficulty_weights")
    if weights is None:
        return torch.tensor(0.0, device=log_prob.device)

    weights = _as_tensor(weights, name="difficulty_weights", device=log_prob.device)
    regularizer = LogWeightRegularizer(num_bins=weights.shape[0])
    return regularizer.compute_regularization(
        log_probs=log_prob,
        ref_log_probs=old_log_prob,
        mask=response_mask,
        weights=weights,
    )


REG_REGISTRY = {
    "none": reg_none,
    "kl": reg_kl,
    "weighted_kl": reg_weighted_kl,
    "preference": reg_preference,
    "mutual_info": reg_mutual_info,
    "log_weight": reg_log_weight,
}
