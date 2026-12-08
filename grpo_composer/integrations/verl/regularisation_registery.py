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
    config_get_context as _config_get_context,
)
from .utils import (
    _as_tensor, 
    _compute_tr_token_weights,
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
    alpha = float(_config_get(config, "info_alpha", 0.5))
    entropy_full = kwargs.get("entropy")
    # Default detach_ori_entropy=False when full-vocab categorical entropy is available (Paper Eq. 2 & 18),
    # and True only when falling back to sampled-action NLL.
    default_detach = entropy_full is None
    detach_ori_entropy = _to_bool_flag(
        _config_get(config, "info_detach_ori_entropy", default_detach),
        default=default_detach,
    )
    regularizer = MutualInformationRegularizer(alpha=alpha, detach_ori_entropy=detach_ori_entropy)

    # Info-GRPO Dynamic Hook Path:
    # log_prob (and optional full-vocab entropy) contains 2G sequences per prompt:
    # first G are original (T_ori), second G are seed-augmented (T_aug).
    is_info_grpo = _config_get(config, "composer_flow", "") == "info_grpo"

    if is_info_grpo:
        G_total = int(kwargs.get("rollout_n", kwargs.get("n", 8)))
        if G_total <= 1 or G_total % 2 != 0:
            raise ValueError(
                "regularizer='mutual_info' requires even rollout.n > 1: "
                f"total original + augmented trajectories, got {G_total}"
            )

        B_micro = log_prob.shape[0]
        if B_micro % G_total != 0:
            raise ValueError(
                f"Microbatch size ({B_micro}) must be cleanly divisible by rollout.n ({G_total}) "
                "for dynamic Info-GRPO mutual info splitting."
            )

        B_prompts = B_micro // G_total
        G = G_total // 2

        lp_reshaped = log_prob.view(B_prompts, G_total, -1)
        mask_reshaped = response_mask.view(B_prompts, G_total, -1)

        T_dim = lp_reshaped.shape[2]
        log_probs_ori = lp_reshaped[:, :G, :].reshape(B_prompts * G, T_dim)
        mask_ori = mask_reshaped[:, :G, :].reshape(B_prompts * G, T_dim)

        log_probs_aug = lp_reshaped[:, G:, :].reshape(B_prompts * G, T_dim)
        mask_aug = mask_reshaped[:, G:, :].reshape(B_prompts * G, T_dim)

        entropy_ori = None
        entropy_aug = None
        if isinstance(entropy_full, torch.Tensor) and entropy_full.shape == log_prob.shape:
            ent_reshaped = entropy_full.view(B_prompts, G_total, T_dim)
            entropy_ori = ent_reshaped[:, :G, :].reshape(B_prompts * G, T_dim)
            entropy_aug = ent_reshaped[:, G:, :].reshape(B_prompts * G, T_dim)

        active_log_prob = log_probs_ori
        active_response_mask = mask_ori
        active_old_log_prob = old_log_prob.view(B_prompts, G_total, T_dim)[:, :G, :].reshape(B_prompts * G, T_dim)

    else:
        raise ValueError("regularizer='mutual_info' requires G_total to be even for dynamic Info-GRPO mutual info splitting.")

    return regularizer.compute_regularization(
        log_probs=active_log_prob,
        ref_log_probs=active_old_log_prob,
        mask=active_response_mask,
        log_probs_aug=log_probs_aug,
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
