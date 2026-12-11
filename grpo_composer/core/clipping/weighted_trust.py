
"""
Weighted Trust Region Clipping Mechanism (TR-GRPO)

From: TR-GRPO paper

Mathematical Form:
------------------
Token weight:
    w_{i,t} = clip(α · (σ(π_θ(o_{i,t}) / τ) - μ), L, U)

Where:
- π_θ(o_{i,t}): Token probability under current policy
- τ: Temperature for scaling
- σ: Sigmoid function
- μ: Offset (typically 0.5 to center sigmoid output)
- α: Scaling factor
- L, U: Clipping bounds for weights

The weighted ratio becomes:
    w_{i,t} · r_{i,t}(θ) instead of just r_{i,t}(θ)

This allows dynamic trust region bounds per token based on the
model's confidence, controlling sharpness of the policy.

Input:
------
- probs_ratio: torch.Tensor, shape (B, G, T) - token-level probability ratios
- token_probs: torch.Tensor, shape (B, G, T) - token probabilities under current policy

Output:
-------
- weighted_clipped_ratio: torch.Tensor, shape (B, G, T)
"""

import torch
from .base import ClippingMechanism


class WeightedTrustRegionClippingMechanism(ClippingMechanism):
    """
    TR-GRPO: Probability-weighted trust region for sharpness control.
    
    Dynamically adjusts trust region bounds per token based on
    the model's confidence (token probability).
    """
    
    def __init__(
        self,
        alpha: float = 2.0,
        tau: float = 9.0,
        mu: float = 0.25,
        weight_lower: float = 1.0,
        weight_upper: float = 1.4,
        clip_epsilon: float = 0.2,
        clip_epsilon_lower: float | None = None,
        clip_epsilon_upper: float | None = None,
        tau_mode: str = "multiply",
    ):
        """
        Args:
            alpha: Scaling factor for weight computation
            tau: Scaling factor for sigmoid input (paper Table 5 uses p * tau; tau_mode="divide" selects p / tau)
            mu: Offset for centering sigmoid output
            weight_lower: Lower bound for token weights (L)
            weight_upper: Upper bound for token weights (U)
            clip_epsilon: Base epsilon for ratio clipping (fallback for symmetric clipping)
            clip_epsilon_lower: Lower trust-region epsilon (ε_l)
            clip_epsilon_upper: Upper trust-region epsilon (ε_h)
            tau_mode: "multiply" (p * tau, active over [1.0, 1.4]) or "divide" (p / tau)
        """
        self.alpha = alpha
        self.tau = tau
        self.mu = mu
        self.tau_mode = str(tau_mode).strip().lower()
        self.weight_lower = weight_lower
        self.weight_upper = weight_upper
        self.clip_epsilon_lower = (
            clip_epsilon if clip_epsilon_lower is None else clip_epsilon_lower
        )
        self.clip_epsilon_upper = (
            clip_epsilon if clip_epsilon_upper is None else clip_epsilon_upper
        )

    def compute_token_weights(self, token_probs: torch.Tensor, detach: bool = True) -> torch.Tensor:
        """
        Compute per-token weights based on model confidence.
        
        w_{i,t} = clip(α · (σ(τ · sg[π_θ(o_{i,t})]) - μ), L, U)
        
        Args:
            token_probs: (B, G, T) token probabilities
            
        Returns:
            weights: (B, G, T) per-token weights
        """
        if detach:
            token_probs = token_probs.detach()

        # Scale probabilities by tau (multiply by default per paper Table 5 ablation)
        scaled_probs = token_probs / self.tau if self.tau_mode in {"divide", "div"} else token_probs * self.tau
        
        # Apply sigmoid
        sigmoid_out = torch.sigmoid(scaled_probs)
        
        # Center and scale
        raw_weights = self.alpha * (sigmoid_out - self.mu)
        
        # Clip weights to [L, U]
        weights = torch.clamp(raw_weights, self.weight_lower, self.weight_upper)
        
        return weights
    
    def clip(
        self,
        probs_ratio: torch.Tensor,
        token_probs: torch.Tensor = None,
        weights: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Apply weighted trust region clipping.
        
        Args:
            probs_ratio: (B, G, T) token-level probability ratios
            token_probs: (B, G, T) token probabilities (to compute weights)
            weights: (B, G, T) pre-computed weights (optional)
            
        Returns:
            clipped_weighted_ratio: (B, G, T)
        """
        # Compute weights if not provided
        if weights is None:
            if token_probs is None:
                raise ValueError("Must provide either token_probs or weights")
            weights = self.compute_token_weights(token_probs)
        
        # Apply weights to ratios
        weighted_ratio = weights * probs_ratio
        
        # Apply standard clipping to weighted ratios
        # The effective bounds are weight-adjusted
        clipped = torch.clamp(
            weighted_ratio,
            1 - self.clip_epsilon_lower,
            1 + self.clip_epsilon_upper,
        )
        
        return clipped
    
    def clip_with_dynamic_bounds(
        self,
        probs_ratio: torch.Tensor,
        token_probs: torch.Tensor
    ) -> torch.Tensor:
        """
        Alternative: Apply dynamic clipping bounds based on weights.
        
        Instead of weighting the ratio, we adjust the clipping bounds
        per token based on confidence.
        
        Args:
            probs_ratio: (B, G, T) token-level probability ratios
            token_probs: (B, G, T) token probabilities
            
        Returns:
            clipped_ratio: (B, G, T)
        """
        weights = self.compute_token_weights(token_probs)
        
        # Dynamic bounds: more confident tokens get tighter bounds
        # Less confident tokens get looser bounds
        epsilon_lower = self.clip_epsilon_lower / weights
        epsilon_upper = self.clip_epsilon_upper * weights
        
        # Per-token clipping
        lower_bound = 1 - epsilon_lower
        upper_bound = 1 + epsilon_upper
        
        clipped = torch.max(torch.min(probs_ratio, upper_bound), lower_bound)
        
        return clipped
