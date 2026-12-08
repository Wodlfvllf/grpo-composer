"""
Mutual Information Regularizer (Info-GRPO)

This module implements the MI-based regularization term for Info-GRPO.

Paper: Info-GRPO
----------------
Addresses the gradient instability of standard entropy used in PPO/GRPO when token probabilities
are extremely small. Instead of maximizing entropy H(π), it maximizes the mutual information
I(τ, z) between trajectories τ and latent variables z.

Formula:
--------
I(τ, z) = H(π) - H(π|z)

Info Regularizer:
    J_Info(θ) = α * H(π_θ(τ|s0)) - H(π_θ(τ|s0, z))

Implementation Logic:
---------------------
1. Standard Entropy H(π): computed over original trajectories (T_ori).
2. Conditional Entropy H(π|z): computed over augmented trajectories (T_aug) conditioned on z.

Loss Term (to minimize):
    L_reg = - λ * ( α * H(T_ori) - H(T_aug|z) )

Wait, the paper says:
    J_Info-GRPO = J_GRPO(T_ori ∪ T_aug) + λ * ( α * H(T_ori) - H(T_aug|z) )

For the REGULARIZER component specifically, we compute the second term.
Input requires two sets of log-probs: one from normal generation (T_ori), 
one from z-conditioned generation (T_aug).
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple, Optional
from .base import Regularizer

class MutualInformationRegularizer(Regularizer):
    """
    Info-GRPO Mutual Information Regularizer (arXiv:2610.34949, Eqs. 2, 5, 7).

    Maximizes relaxed mutual information J_Info = α * H(π_θ(T_ori | s_0)) - H(π_θ(T_aug | s_0, z))
    using full-vocabulary categorical Shannon token entropies when provided.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        detach_ori_entropy: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        self.detach_ori_entropy = detach_ori_entropy

    def compute_regularization(
        self,
        log_probs: torch.Tensor,            # (B, T) or (B, G, T)
        ref_log_probs: torch.Tensor,        # (B, T) or (B, G, T)
        mask: torch.Tensor,                 # (B, T) or (B, G, T)
        log_probs_aug: torch.Tensor = None, # (B, T) or (B, G, T)
        mask_aug: torch.Tensor = None,      # (B, T) or (B, G, T)
        entropy: torch.Tensor = None,       # Optional full-vocab token Shannon entropy H(π_θ(·|s_t))
        entropy_aug: torch.Tensor = None,   # Optional full-vocab token Shannon entropy H(π_θ(·|s_t, z))
        **kwargs: Any,
    ) -> torch.Tensor:
        if mask_aug is None:
            raise ValueError("MutualInformationRegularizer requires 'mask_aug'.")

        use_categorical_entropy = entropy is not None and entropy_aug is not None
        if not use_categorical_entropy and log_probs_aug is None:
            raise ValueError(
                "MutualInformationRegularizer requires either ('entropy', 'entropy_aug') or 'log_probs_aug'."
            )

        token_count = mask.sum(dim=-1) + 1e-8
        token_count_aug = mask_aug.sum(dim=-1) + 1e-8

        if use_categorical_entropy:
            # Paper Eq. (2): exact categorical Shannon entropy per visited prefix state
            H_ori = ((entropy * mask).sum(dim=-1) / token_count).mean()
            if self.detach_ori_entropy:
                H_ori = H_ori.detach()
            H_aug = ((entropy_aug * mask_aug).sum(dim=-1) / token_count_aug).mean()
        else:
            # Fallback when logits/categorical entropies are unavailable:
            # detach H_ori by default if caller requested detach_ori_entropy to prevent sampled-NLL inversion.
            H_ori = (-(log_probs * mask).sum(dim=-1) / token_count).mean()
            if self.detach_ori_entropy:
                H_ori = H_ori.detach()
            H_aug = (-(log_probs_aug * mask_aug).sum(dim=-1) / token_count_aug).mean()

        reg_loss = -(self.alpha * H_ori - H_aug)

        if kwargs.get("return_metrics", False):
            metrics = {
                "actor/info_h_ori": H_ori.detach().item(),
                "actor/info_h_aug": H_aug.detach().item(),
                "actor/info_mi_surrogate": (self.alpha * H_ori.detach() - H_aug.detach()).item(),
            }
            return reg_loss, metrics

        return reg_loss
