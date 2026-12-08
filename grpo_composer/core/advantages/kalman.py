"""
KRPO: Kalman Filter-Based Advantage Estimation

Paper: KRPO

Components Changed (from base GRPO):
- Mean: Replaced with Kalman Filter state estimate x̂_{t|t}
- Std Dev: Replaced with √P_{t|t} (uncertainty variance)
- Reward: No change

Mathematical Form:
    A_i = (r_i - x̂_{t|t}) / (√P_{t|t} + ε)

Where:
    x̂_{t|t} = Kalman Filter state estimate (dynamic baseline)
    P_{t|t} = Posterior covariance (uncertainty)
"""

import torch
from .base import AdvantageFunction
class KalmanAdvantageFunction(AdvantageFunction):
    """KRPO 1D Kalman-filter advantage estimator (arXiv:2505.07527, Eqs. 1-6).

    Runs a causal 1D random-walk Kalman filter sequentially across the G rollouts
    ``i = 1, ..., G`` of each prompt group, resetting the filter state per prompt
    so baselines never leak across unrelated prompts.
    """

    def __init__(
        self,
        process_noise: float = 1e-5,      # Q (paper default: 1e-5)
        measurement_noise: float = 1e-2,  # R (paper default: 1e-2)
        epsilon: float = 1e-8,
        init_x: float = 0.0,
        init_P: float = 1.0,
    ):
        super().__init__()
        self.Q = float(process_noise)
        self.R = float(measurement_noise)
        self.epsilon = float(epsilon)
        self.init_x = float(init_x)
        self.init_P = float(init_P)

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rewards: (B, G) rewards per prompt group
        Returns:
            advantages: (B, G) sequential Kalman-filtered advantages per prompt
        """
        squeeze_row = False
        if rewards.ndim == 1:
            rewards = rewards.unsqueeze(0)
            squeeze_row = True
        if rewards.ndim != 2:
            raise ValueError(f"KalmanAdvantageFunction expects 2D (B, G) rewards, got {tuple(rewards.shape)}")

        B, G = rewards.shape
        device = rewards.device
        dtype = rewards.dtype

        x_hat = torch.full((B,), self.init_x, device=device, dtype=torch.float32)
        P = float(self.init_P)
        advantages = torch.empty((B, G), device=device, dtype=torch.float32)

        rewards_f32 = rewards.to(dtype=torch.float32)
        for i in range(G):
            # Predict step (Eqs. 1-2): x_{i|i-1} = x_{i-1|i-1}, P_{i|i-1} = P_{i-1|i-1} + Q
            x_pred = x_hat
            P_pred = P + self.Q

            # Update step (Eqs. 3-5)
            K = P_pred / (P_pred + self.R)
            r_i = rewards_f32[:, i]
            x_hat = x_pred + K * (r_i - x_pred)
            P = (1.0 - K) * P_pred

            # Advantage (Eq. 6): A_i = (r_i - x_{i|i}) / (sqrt(P_{i|i}) + eps)
            denom = (P ** 0.5) + self.epsilon
            advantages[:, i] = (r_i - x_hat) / denom

        out = advantages.to(dtype=dtype)
        return out.squeeze(0) if squeeze_row else out