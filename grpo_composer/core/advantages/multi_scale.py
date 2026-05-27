from itertools import combinations
from math import comb

import torch
from typing import Union, List

from .base import AdvantageFunction


class MultiScaleAdvantageFunction(AdvantageFunction):
    """
    MS-GRPO: Multi-Scale Advantage via sampled subgroup comparisons

    Calculates advantages over exact small subgroup sets or randomly sampled
    subgroups of various scales to avoid combinatorial explosion.
    
    Paper: Multi-Scale Group Relative Policy Optimization (MS-GRPO)
    """

    def __init__(
        self,
        tau_min: int = 2,
        num_scales: int = 4,
        samples_per_scale: int = 4,
        weights: Union[List[float], torch.Tensor] = None,
        epsilon: float = 1e-8,
    ):
        """
        Args:
            tau_min: Minimum scale size (must be >= 2 for std).
            num_scales (M): Number of different subgroup sizes (τ) to use.
                            Scales are evenly spaced between tau_min and G.
            samples_per_scale (K): Number of anchored subgroups to sample per scale
                                   when exact enumeration is too expensive.
            weights: List of weights for each scale. Defaults to uniform.
            epsilon: Small constant to avoid division by zero in variance computation.
        """
        super().__init__()
        self.tau_min = max(tau_min, 2)
        self.num_scales = max(int(num_scales), 1)
        self.samples_per_scale = max(int(samples_per_scale), 1)
        self.weights = weights
        self.epsilon = epsilon

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """
        Compute MS-GRPO advantages using evenly spaced scales and sampled subgroups.
        
        Args:
            rewards: Tensor of shape (1, G) containing sequence scores for a single prompt group.
                     (veRL batches are grouped by prompt in `advantages.py`).
        Returns:
            advantages: Tensor of shape (1, G) containing multi-scale advantages.
        """
        # rewards comes in as (1, G) from advantages.py _compute_groupwise
        if rewards.ndim == 1:
            rewards = rewards.unsqueeze(0)
            
        B, G = rewards.shape
        if G < 2:
            return torch.zeros_like(rewards)
        rewards = rewards.unsqueeze(-1)  # (1, G, 1) to match vectorized math

        num_scales = min(self.num_scales, max(1, G - self.tau_min + 1))
        
        # 1. Determine the scales (τ values) to use
        # E.g., if G=16, tau_min=2, num_scales=4, scales might be [2, 6, 11, 16]
        scales = torch.linspace(self.tau_min, G, num_scales, device=rewards.device).long()
        scales = torch.unique(scales) # Handle cases where G is very small
        actual_num_scales = len(scales)

        # 2. Configure weights
        if self.weights is None:
            weights = torch.ones(actual_num_scales, device=rewards.device) / actual_num_scales
        else:
            weights = torch.tensor(self.weights, device=rewards.device, dtype=rewards.dtype)
            if weights.ndim != 1:
                raise ValueError(f"ms_weights must be 1D, got shape {tuple(weights.shape)}")
            if len(weights) > actual_num_scales:
                weights = weights[:actual_num_scales]
            if len(weights) != actual_num_scales:
                raise ValueError(
                    f"ms_weights must provide one weight per selected scale, got {len(weights)} weights "
                    f"for {actual_num_scales} scales"
                )
            if torch.any(weights < 0):
                raise ValueError("ms_weights must be non-negative")
            if torch.sum(weights) <= 0:
                raise ValueError("ms_weights must sum to a positive value")
            weights = weights / weights.sum()

        device = rewards.device
        dtype = rewards.dtype
        
        all_scale_advantages = []

        # 3. Exact-or-random response-anchored subgroup sampling
        for scale_idx, tau in enumerate(scales):
            tau = tau.item()
            K = self.samples_per_scale
            
            # If tau is G, there's only 1 possible subgroup (the full group).
            if tau == G:
                K_actual = 1
                # Shape: (1, G) containing indices 0.
                subgroup_indices = torch.zeros(1, G, dtype=torch.long, device=device)
            elif comb(G - 1, tau - 1) <= K:
                groups = []
                for g in range(G):
                    others = [idx for idx in range(G) if idx != g]
                    groups.append([[g, *combo] for combo in combinations(others, tau - 1)])
                subgroup_indices = torch.tensor(groups, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1, -1, -1)
                K_actual = subgroup_indices.shape[2]
            else:
                K_actual = K
                # Create mask of shape (B, G, K_actual, G)
                rand_indices = torch.rand(B, G, K_actual, G, device=device).argsort(dim=-1)
                
                # Ensure that index `g` is always part of its own sampled subgroups!
                g_idx = torch.arange(G, device=device).view(1, G, 1, 1).expand(B, G, K_actual, 1)
                mask_neq_g = rand_indices != g_idx
                
                _, valid_idx_pos = torch.sort(mask_neq_g.long(), dim=-1, descending=True)
                other_indices = torch.gather(rand_indices, -1, valid_idx_pos)[..., :tau-1]
                
                # Combine `g` and the other random indices to form the subgroup!
                subgroup_indices = torch.cat([g_idx, other_indices], dim=-1) # (B, G, K_actual, tau)

            # 4. Extract Rewards for Subgroups
            if tau == G:
                # Full scale shortcut: (B, G, 1) -> (B, 1, 1, G, 1) -> (B, G, K=1, tau=G, T=1)
                sub_rewards = rewards.unsqueeze(1).unsqueeze(2).expand(B, G, 1, G, 1)
                r_i = rewards.unsqueeze(2)  # (B, G, K=1, 1)
            else:
                # Expand rewards: (B, 1, 1, G, 1)
                rewards_expanded = rewards.view(B, 1, 1, G, -1).expand(B, G, K_actual, G, -1)
                # Expand indices: (B, G, K, tau, 1)
                indices_expanded = subgroup_indices.unsqueeze(-1).expand(-1, -1, -1, -1, 1)
                
                sub_rewards = torch.gather(rewards_expanded, 3, indices_expanded)
                r_i = sub_rewards[..., 0, :] # (B, G, K, 1)

            # 5. Compute Advantage within the Subgroup
            mu_S = sub_rewards.mean(dim=3) # (B, G, K, 1)
            
            # Use unbiased=False to prevent std blowup on tiny τ subsets
            sigma_S = sub_rewards.std(dim=3, unbiased=False) + self.epsilon # (B, G, K, 1)
            
            adv_S = (r_i - mu_S) / sigma_S # (B, G, K, 1)
            
            # Average across the K samples for this scale
            avg_adv_scale = adv_S.mean(dim=2) # (B, G, 1)
            all_scale_advantages.append(avg_adv_scale)

        # 6. Weighted Sum Across Scales
        all_scale_advantages = torch.stack(all_scale_advantages, dim=-1) # (B, G, 1, num_scales)
        weights_view = weights.view(1, 1, 1, -1)
        final_advantages = (all_scale_advantages * weights_view).sum(dim=-1) # (B, G, 1)

        return final_advantages.squeeze(-1) # (B, G)