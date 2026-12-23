"""Info-GRPO relaxed mutual information regularizer (arXiv:2610.34949, Eqs. 2, 5, 7)."""

from typing import Any

import torch

from .base import Regularizer


def _mean_prompt_entropy(entropy: torch.Tensor | None, mask: torch.Tensor) -> torch.Tensor:
    if not isinstance(entropy, torch.Tensor) or not entropy.is_floating_point():
        raise ValueError(
            "Info-GRPO requires full-vocabulary categorical entropy for both rollout branches."
        )
    if entropy.ndim not in (2, 3) or entropy.shape != mask.shape:
        raise ValueError(
            "Info-GRPO categorical entropy and mask must match in shape (G, T) or (B, G, T), "
            f"got {entropy.shape} and {mask.shape}."
        )

    # Eq. 2 sums over trajectories and valid tokens. Accumulate long traces in at least FP32.
    valid_entropy = entropy.masked_fill(~mask.bool(), 0)
    sum_dtype = torch.promote_types(entropy.dtype, torch.float32)
    return valid_entropy.sum(dim=(-2, -1), dtype=sum_dtype).mean()


class MutualInformationRegularizer(Regularizer):
    """Return H_aug - alpha * H_ori, before the policy loss applies the coefficient.

    Each branch contains G trajectories for one prompt (G, T) or B prompts (B, G, T).
    Sampled log probabilities are accepted for interface compatibility, not as entropies.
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
        log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        mask: torch.Tensor,
        log_probs_aug: torch.Tensor | None = None,
        mask_aug: torch.Tensor | None = None,
        entropy: torch.Tensor | None = None,
        entropy_aug: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        if mask_aug is None:
            raise ValueError("MutualInformationRegularizer requires 'mask_aug'.")
        if mask.shape[:-1] != mask_aug.shape[:-1]:
            raise ValueError("Info-GRPO branches must have matching prompt and rollout dimensions.")

        H_ori = _mean_prompt_entropy(entropy, mask)
        if self.detach_ori_entropy:
            H_ori = H_ori.detach()
        H_aug = _mean_prompt_entropy(entropy_aug, mask_aug)
        reg_loss = H_aug - self.alpha * H_ori

        if kwargs.get("return_metrics", False):
            metrics = {
                "actor/info_h_ori": H_ori.detach().item(),
                "actor/info_h_aug": H_aug.detach().item(),
                "actor/info_mi_surrogate": -reg_loss.detach().item(),
            }
            return reg_loss, metrics

        return reg_loss
