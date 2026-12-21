"""
Length-Dependent Reward Calculator (GRPO-LEAD)

Implements length-dependent accuracy reward that encourages concise
mathematical reasoning by penalizing verbose solutions.

Formula:
    z_i = (length(o_i) - μ) / (σ + ε)
    R_accuracy(o|q) = exp(-α * z_i),  if o is correct
                    = -1,              if o is incorrect

Where:
    - μ: Mean length of CORRECT responses only
    - σ: Sample standard deviation of CORRECT response lengths per prompt
    - z_i: Standardized length deviation
    - α: Length penalty strength (paper uses α=0.05)
    - ε: Numerical stability constant

Design:
    - Statistics computed ONLY over correct responses
    - Incorrect responses get fixed penalty of -1
    - Shorter correct responses get reward > 1.0 (boost)
    - Longer correct responses get reward < 1.0 (penalty)

Input:  
    responses: List of token sequences (List[List[int]])
    labels: Binary correctness labels (1=correct, 0=incorrect)
Output: 
    torch.Tensor matching labels: (G,) or (B, G)
"""

import torch


class LengthDependentRewardCalculator:
    """
    GRPO-LEAD: Length-Dependent Accuracy Reward.
    
    Promotes brevity among correct responses using standardized
    length-based penalties.
    
    Args:
        alpha: Length penalty strength (default: 0.05 from paper)
        epsilon: Numerical stability constant (default: 1e-6)
        incorrect_penalty: Reward for incorrect responses (default: -1.0)
    
    Example:
        >>> calc = LengthDependentRewardCalculator(alpha=0.05)
        >>> responses = [[1,2,3], [1,2,3,4,5,6], [1,2]]
        >>> labels = torch.tensor([1, 1, 0])
        >>> rewards = calc.compute_rewards(responses, labels)
        # Short correct boosted, long correct penalized, wrong = -1
    """
    
    def __init__(
        self,
        alpha: float = 0.05,
        epsilon: float = 1e-6,
        incorrect_penalty: float = -1.0
    ) -> None:
        self.alpha = alpha
        self.epsilon = epsilon
        self.incorrect_penalty = incorrect_penalty

    def compute_from_lengths(self, lengths: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Standardize over correct siblings only, along the last (rollout) axis."""
        if labels.ndim not in (1, 2) or lengths.shape != labels.shape:
            raise ValueError("LEAD lengths and labels must have matching [G] or [B, G] shapes")
        correct = labels == 1
        lengths = lengths.to(device=labels.device, dtype=torch.float32)
        count = correct.sum(dim=-1, keepdim=True)
        mean = (lengths * correct).sum(dim=-1, keepdim=True) / count.clamp_min(1)
        centered = (lengths - mean) * correct
        # A single correct answer has zero deviation and receives exactly 1.
        variance = centered.square().sum(dim=-1, keepdim=True) / (count - 1).clamp_min(1)
        z = centered / (variance.sqrt() + self.epsilon)
        return torch.where(correct, torch.exp(-self.alpha * z), self.incorrect_penalty)

    def compute_rewards(
        self, responses: list[list[int]] | list[list[list[int]]], labels: torch.Tensor
    ) -> torch.Tensor:
        """Accept flat token sequences or one list of sequences per prompt."""
        if labels.ndim == 2 and any(row and isinstance(row[0], list) for row in responses):
            if len(responses) != labels.shape[0] or any(len(row) != labels.shape[1] for row in responses):
                raise ValueError("LEAD response groups must match the [B, G] labels")
            sizes = []
            for row in responses:
                for seq in row:
                    if not isinstance(seq, list):
                        raise ValueError("LEAD cannot mix flat and nested response groups")
                    sizes.append(len(seq))
        else:
            sizes = [len(seq) for seq in responses]
        if len(sizes) != labels.numel():
            raise ValueError("LEAD requires one label per response")
        lengths = torch.tensor(sizes, device=labels.device).reshape_as(labels)
        return self.compute_from_lengths(lengths, labels)