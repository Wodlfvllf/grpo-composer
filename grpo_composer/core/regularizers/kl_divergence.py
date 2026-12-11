"""
KL Divergence Regularizers

This module implements Kullback-Leibler (KL) divergence penalties.
KL regularization keeps the policy close to the reference model to prevent reward hacking
and maintain generation quality.

Paper References:
-----------------
1. Standard GRPO KL (DeepSeekMath Eq. 3 & Eq. 4):
   - Uses Schulman's unbiased, non-negative k3 (`low_var_kl`) estimator:
       D_KL(π_θ || π_ref) = π_ref / π_θ - log(π_ref / π_θ) - 1 >= 0
   - Aggregated inside the per-sequence token mean: (1/G) Σ_i (1/|o_i|) Σ_t D_KL.

2. No-KL Variants (beta=0):
   - Dr.GRPO, DAPO, GRPO-LEAD, P-GRPO, DARO, TIC-GRPO remove the KL penalty.

3. TR-GRPO: Weighted KL Divergence
   - D_KL[w; π_θ || π_ref] = w * (π_ref / π_θ) - log(w * (π_ref / π_θ)) - 1
   - Aggregated over global valid tokens: (1 / Σ_i |o_i|) Σ_i Σ_t D_KL[w].
"""

from __future__ import annotations

from typing import Any

import torch

from .base import Regularizer


def _compute_token_kl(
    log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    kl_type: str = "low_var_kl",
) -> torch.Tensor:
    mode = str(kl_type or "low_var_kl").strip().lower()
    use_straight_through = mode.endswith("+")
    base_mode = mode[:-1] if use_straight_through else mode

    if base_mode in {"low_var_kl", "k3", "schulman"}:
        log_ref_over_pi = torch.clamp(ref_log_probs - log_probs, min=-20.0, max=20.0)
        ref_over_pi = torch.exp(log_ref_over_pi)
        forward_kl = ref_over_pi - log_ref_over_pi - 1.0
    elif base_mode in {"mse", "k2"}:
        forward_kl = 0.5 * (log_probs - ref_log_probs).square()
    elif base_mode == "abs":
        forward_kl = (log_probs - ref_log_probs).abs()
    elif base_mode in {"kl", "k1"}:
        forward_kl = log_probs - ref_log_probs
    else:
        raise ValueError(
            f"Unknown kl_type={kl_type!r}. Expected one of: low_var_kl (k3), k3+, mse (k2), abs, kl (k1)."
        )

    if not use_straight_through or base_mode in {"mse", "k2"}:
        return forward_kl

    backward_kl = 0.5 * (log_probs - ref_log_probs).square()
    return backward_kl - backward_kl.detach() + forward_kl.detach()


def _aggregate_token_kl(
    kl_tokens: torch.Tensor,
    mask: torch.Tensor,
    agg_mode: str = "token_mean",
) -> torch.Tensor:
    mode = str(agg_mode or "token_mean").strip().lower()
    mask_f = mask.to(dtype=kl_tokens.dtype)

    if mode in {"token_mean", "seq_mean_token_mean", "verl_seq_mean_token_mean", "group_uniform", "trajectory_level"}:
        token_counts = mask_f.sum(dim=-1)
        seq_kl = (kl_tokens * mask_f).sum(dim=-1) / (token_counts + 1e-8)
        valid_seqs = (token_counts > 0).to(dtype=kl_tokens.dtype)
        return (seq_kl * valid_seqs).sum() / valid_seqs.sum().clamp(min=1.0)

    if mode in {"global_token", "token-mean", "verl_token_mean"}:
        return (kl_tokens * mask_f).sum() / (mask_f.sum() + 1e-8)

    if mode in {"token_sum", "seq_mean_token_sum", "verl_seq_mean_token_sum"}:
        token_counts = mask_f.sum(dim=-1)
        const_denom = float(max(1, mask_f.shape[-1]))
        seq_kl = (kl_tokens * mask_f).sum(dim=-1) / const_denom
        valid_seqs = (token_counts > 0).to(dtype=kl_tokens.dtype)
        return (seq_kl * valid_seqs).sum() / valid_seqs.sum().clamp(min=1.0)

    raise ValueError(
        f"Unknown KL agg_mode={agg_mode!r}. Expected one of: token_mean, global_token, token_sum."
    )


class KLDivergenceRegularizer(Regularizer):
    """
    Standard KL Divergence Regularizer (DeepSeekMath Eq. 3 & Eq. 4).

    Defaults to Schulman's unbiased non-negative k3 (`low_var_kl`) estimator
    aggregated per sequence via `(1/G) Σ_i (1/|o_i|) Σ_t D_KL`.
    """

    def __init__(self, kl_type: str = "low_var_kl", agg_mode: str = "token_mean"):
        super().__init__()
        self.kl_type = kl_type
        self.agg_mode = agg_mode

    def compute_regularization(
        self,
        log_probs: torch.Tensor,        # (B, T) or (B, G, T)
        ref_log_probs: torch.Tensor,    # (B, T) or (B, G, T)
        mask: torch.Tensor,             # (B, T) or (B, G, T)
        rewards: torch.Tensor = None,   # (B,) or (B, G) - optional, unused
        **kwargs: Any,
    ) -> torch.Tensor:
        kl_type = kwargs.get("kl_type", self.kl_type)
        agg_mode = kwargs.get("agg_mode", self.agg_mode)
        kl_tokens = _compute_token_kl(log_probs, ref_log_probs, kl_type=kl_type)
        return _aggregate_token_kl(kl_tokens, mask, agg_mode=agg_mode)


class WeightedKLDivergenceRegularizer(Regularizer):
    """
    Weighted KL Divergence Regularizer (TR-GRPO Eq. 11).

    Formula:
        D_KL[w; π_θ || π_ref] = w * (π_ref / π_θ) - log(w * (π_ref / π_θ)) - 1
    """

    def __init__(self, agg_mode: str = "global_token"):
        super().__init__()
        self.agg_mode = agg_mode

    def compute_regularization(
        self,
        log_probs: torch.Tensor,        # (B, T) or (B, G, T)
        ref_log_probs: torch.Tensor,    # (B, T) or (B, G, T)
        rewards: torch.Tensor = None,   # (B,) or (B, G) - optional, unused
        mask: torch.Tensor = None,      # (B, T) or (B, G, T)
        weights: torch.Tensor = None,   # (B, T) or (B, G, T) - Required for TR-GRPO
        **kwargs: Any,
    ) -> torch.Tensor:
        if weights is None:
            raise ValueError("WeightedKLDivergenceRegularizer requires 'weights' argument.")
        if mask is None:
            raise ValueError("WeightedKLDivergenceRegularizer requires 'mask' argument.")

        log_ref_over_pi = torch.clamp(ref_log_probs - log_probs, min=-20.0, max=20.0)
        ref_over_pi = torch.exp(log_ref_over_pi)
        weighted_ratio = torch.clamp(weights * ref_over_pi, min=1e-8)
        weighted_kl = weighted_ratio - torch.log(weighted_ratio) - 1.0

        agg_mode = kwargs.get("agg_mode", self.agg_mode)
        return _aggregate_token_kl(weighted_kl, mask, agg_mode=agg_mode)
