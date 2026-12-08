"""
Preference Regularizers

This module implements preference-based regularization (AMIR-GRPO).
Uses prompt-local reward rankings to form implicit preference pairs and apply
DPO-style loss.

Paper: AMIR-GRPO
----------------
Adds a DPO-style contrastive preference regularizer using implicit preference
pairs from intra-group reward rankings.

Formulas:
---------
1. Implicit Preference Set:
   S(q) = {(i, j) | r_i > r_j, r_i - r_j > delta_r}
   Only pairs with sufficient reward gap are considered.

2. DPO-Style Logit:
   z_{i,j}(theta) = beta_DPO * [(ell_theta(q, o_i) - ell_ref(q, o_i)) -
                                (ell_theta(q, o_j) - ell_ref(q, o_j))]
   where ell is length-normalized log-probability.

3. Preference Regularizer:
   J_pref(theta) = E_{(q,i,j) ~ S} [ log sigmoid(z_{i,j}(theta)) ]

4. Final Objective:
   J_AMIR-GRPO(theta) = J_GRPO(theta) + lambda_reg * J_pref(theta)

Note on sign convention:
   J_pref is a reward to maximize. Since we minimize loss in the composer,
   we return -J_pref so that loss = pg_loss + lambda_reg * (-J_pref).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .base import Regularizer


def _uid_groups(uid: Any, batch_size: int) -> list[list[int]]:
    if isinstance(uid, torch.Tensor):
        uid_values = uid.detach().cpu().tolist()
    else:
        tolist = getattr(uid, "tolist", None)
        uid_values = tolist() if callable(tolist) else list(uid)

    if len(uid_values) != batch_size:
        raise ValueError(f"uid length must match batch size {batch_size}, got {len(uid_values)}")

    groups: dict[Any, list[int]] = {}
    group_order: list[Any] = []
    for idx, key in enumerate(uid_values):
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(idx)
    return [groups[key] for key in group_order]


def _resolve_rollout_n(kwargs: dict[str, Any]) -> int | None:
    rollout_n = kwargs.get("rollout_n")
    if rollout_n is None:
        rollout_n = kwargs.get("n")
    if rollout_n is None:
        return None
    try:
        return int(rollout_n)
    except Exception as exc:
        raise ValueError(f"rollout_n must be an integer, got {rollout_n!r}") from exc


class PreferenceRegularizer(Regularizer):
    """AMIR-GRPO preference regularizer with prompt-local pair construction."""

    def __init__(
        self,
        beta_dpo: float = 0.1,
        delta_reward: float = 0.0,
    ):
        super().__init__()
        self.beta_dpo = beta_dpo
        self.delta_reward = delta_reward

    def compute_regularization(
        self,
        log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        rewards: torch.Tensor,
        mask: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Compute AMIR preference loss independently within each prompt uid group.

        Shape flow:
            log_probs/ref_log_probs/mask: (B, T)
            rewards: (B,)
            uid: length B, with rollout siblings sharing the same uid
        """
        batch_size = log_probs.shape[0]

        uid = kwargs.get("uid")
        if uid is None:
            uid = kwargs.get("composer_uid")
        if uid is None:
            raise ValueError("AMIR preference regularization requires uid for prompt-local pair construction.")

        groups = _uid_groups(uid, batch_size)
        rollout_n = _resolve_rollout_n(kwargs)
        if rollout_n is not None:
            bad_group_sizes = sorted({len(indices) for indices in groups if len(indices) != rollout_n})
            if bad_group_sizes:
                raise ValueError(
                    "AMIR preference regularization requires complete rollout groups per microbatch: "
                    f"expected every uid count to equal rollout_n={rollout_n}, got sizes {bad_group_sizes}."
                )

        import os

        if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
            print(
                f"[composer-debug][preference] B={batch_size} "
                f"groups={len(groups)} log_probs={log_probs.shape} "
                f"ref_log_probs={ref_log_probs.shape} identical={torch.equal(log_probs, ref_log_probs)}"
            )

        seq_lengths = mask.sum(dim=-1).clamp(min=1)
        ell_theta = (log_probs * mask).sum(dim=-1) / seq_lengths
        ell_ref = (ref_log_probs * mask).sum(dim=-1) / seq_lengths
        log_ratio = ell_theta - ell_ref

        valid_logits: list[torch.Tensor] = []
        zero = log_ratio.sum() * 0.0

        for indices in groups:
            idx_tensor = torch.as_tensor(indices, dtype=torch.long, device=log_probs.device)
            group_rewards = rewards.index_select(0, idx_tensor)
            group_log_ratio = log_ratio.index_select(0, idx_tensor)

            reward_diffs = group_rewards.unsqueeze(1) - group_rewards.unsqueeze(0)
            valid_pairs_mask = reward_diffs > self.delta_reward

            if not valid_pairs_mask.any():
                continue

            log_ratio_diffs = group_log_ratio.unsqueeze(1) - group_log_ratio.unsqueeze(0)
            valid_logits.append((log_ratio_diffs * self.beta_dpo)[valid_pairs_mask])

        if not valid_logits:
            return zero
        # AMIR-GRPO Sec. 2.2: average over all valid intra-prompt pairs 1 / Σ_q |S(q)|.
        all_valid_z = torch.cat(valid_logits, dim=0)
        return -F.logsigmoid(all_valid_z).mean()