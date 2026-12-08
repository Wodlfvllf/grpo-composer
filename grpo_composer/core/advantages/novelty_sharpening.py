"""
XRPO: Novelty-Guided Advantage Sharpening for Exploitation

Paper: XRPO

Components Changed (from base GRPO):
- Adds novelty bonus to advantage for novel yet correct sequences
- Expands policy boundary by boosting rare correct solutions

Mathematical Form:
    Log-likelihood score:
        s(y) = (1/|y|) * Σ_t log π_θ(y_t | x, y_{<t})

    Novelty (relative to group average):
        η_i = exp(s(y_i) - s̄)

    Advantage sharpening:
        A⁺_i = A_i + min(max(λ_novelty * (1 - η_i), 0), κ_clip * A_i)

Effect:
    Boosts novel yet correct sequences, expands policy boundary
"""

from .base import AdvantageFunction
import torch


class NoveltySharpeningAdvantageFunction(AdvantageFunction):
    """
    XRPO novelty-guided advantage sharpening (arXiv:2510.06672, Eqs. 4-6).

    Boosts advantages exclusively for novel (low-likelihood) rollouts that
    achieve full reward (R(x, y_i) >= full_reward_threshold and A_i > 0).
    """

    def __init__(
        self,
        lambda_novelty: float = 2.5,
        kappa_clip: float = 0.5,
        full_reward_threshold: float = 1.0,
        epsilon: float = 1e-8,
    ):
        super().__init__()
        self.lambda_novelty = lambda_novelty
        self.kappa_clip = kappa_clip
        self.full_reward_threshold = full_reward_threshold
        self.epsilon = epsilon

    def compute_advantages(
        self,
        rewards: torch.Tensor,
        log_probs: torch.Tensor,
        response_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            rewards: (B, G) rewards
            log_probs: (B, G, T) per-token log probabilities
            response_mask: Optional (B, G, T) binary mask for valid response tokens

        Returns:
            advantages: (B, G) novelty-sharpened advantages
        """
        if response_mask is not None:
            mask_f = response_mask.to(device=log_probs.device, dtype=log_probs.dtype)
            lengths = mask_f.sum(dim=-1).clamp(min=1.0)
            s = (log_probs * mask_f).sum(dim=-1) / lengths  # (B, G)
        else:
            s = log_probs.mean(dim=-1)  # (B, G)

        # Group average (Eq. 4)
        s_bar = s.mean(dim=-1, keepdim=True)  # (B, 1)

        # Sequence novelty: η_i = exp(s(y_i) - s̄) (Eq. 5)
        eta = torch.exp(torch.clamp(s - s_bar, min=-20.0, max=20.0))  # (B, G)

        # Base advantage: (r - μ) / σ
        mean = rewards.mean(dim=-1, keepdim=True)
        std = rewards.std(dim=-1, keepdim=True) + self.epsilon
        base_advantage = (rewards - mean) / std

        # Novelty bonus (Eq. 6): applied ONLY to full-reward positive-advantage rollouts
        novelty_bonus = torch.clamp(self.lambda_novelty * (1.0 - eta), min=0.0)
        cap = self.kappa_clip * torch.clamp(base_advantage, min=0.0)
        clamped_bonus = torch.minimum(novelty_bonus, cap)

        full_reward_mask = (rewards >= (self.full_reward_threshold - 1e-6)) & (base_advantage > 0.0)
        adjusted_advantage = torch.where(
            full_reward_mask,
            base_advantage + clamped_bonus,
            base_advantage,
        )

        return adjusted_advantage
