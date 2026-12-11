"""
Dr.GRPO: Token Sum Aggregation (No Length Normalization)

Paper: Dr.GRPO

Components Changed (from base GRPO):
- Removes 1/|o_i| per-sequence length normalization
- Sums tokens instead of averaging

Mathematical Form:
    Standard GRPO:
        L = (1/G) * Σ_i (1/|o_i|) * Σ_t loss_{i,t}

    Dr.GRPO:
        L = (1/G) * Σ_i Σ_t loss_{i,t}

Rationale:
    Avoids gradient dilution for longer sequences.
    Longer correct responses get proportionally more gradient signal.
"""
import os
import torch
from .base import AggregationFunction


class TokenSumAggregation(AggregationFunction):
    """Dr.GRPO unbiased constant-normalized token sum aggregation (arXiv:2503.20783, main.tex:498).

    Computes ``(1 / B) * sum_i (1 / C) * sum_t loss_{i,t} * mask_{i,t}`` where ``C`` is a
    fixed constant (``max_tokens`` if specified, otherwise ``mask.shape[-1]``, i.e. the
    fixed ``max_response_length``). Unlike ``token_mean`` (which divides by variable ``|o_i|``),
    dividing by constant ``C`` introduces zero length bias while keeping loss and gradient
    norms at O(1) scale so ``grad_clip`` and auxiliary regularizers remain well-calibrated.
    """

    def __init__(self, max_tokens: int | float | None = None):
        super().__init__()
        self.max_tokens = float(max_tokens) if max_tokens is not None else None

    def aggregate(
        self,
        loss_per_token: torch.Tensor,   # (B, T) — pre-computed per-token surrogate losses
        mask: torch.Tensor,             # (B, T) — 1=valid token, 0=padding
        **kwargs,
    ) -> torch.Tensor:
        if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
            print("🧮 [DEBUG] TokenSumAggregation: Running Dr. GRPO constant-normalized token_sum math!")

        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        denom = float(max_tokens) if (max_tokens is not None and float(max_tokens) > 0.0) else float(max(1, mask.shape[-1]))

        # Per-sequence token SUM normalized by constant generation budget C (NO variable 1/|o_i| bias)
        seq_loss = (loss_per_token * mask).sum(dim=-1) / denom
        total = seq_loss.mean()
        if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
            token_count = mask.sum(dim=-1)
            print(
                "🧮 [DEBUG] TokenSumAggregation stats | "
                f"B={loss_per_token.shape[0]} C={denom:.0f} "
                f"token_count(mean/min/max)="
                f"{float(token_count.mean().item()):.2f}/"
                f"{float(token_count.min().item()):.0f}/"
                f"{float(token_count.max().item()):.0f} "
                f"seq_norm_sum(mean/min/max)="
                f"{float(seq_loss.mean().item()):.6f}/"
                f"{float(seq_loss.min().item()):.6f}/"
                f"{float(seq_loss.max().item()):.6f} "
                f"total={float(total.item()):.6f}"
            )
        return total
