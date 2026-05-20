from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from grpo_composer.core.regularizers.preference import PreferenceRegularizer


def test_preference_regularizer_groups_pairs_by_uid() -> None:
    regularizer = PreferenceRegularizer(beta_dpo=1.0, delta_reward=0.0)
    log_probs = torch.tensor([[1.0], [0.0], [-10.0], [10.0]])
    ref_log_probs = torch.zeros_like(log_probs)
    rewards = torch.tensor([2.0, 0.0, 100.0, 99.0])
    mask = torch.ones_like(log_probs)
    uid = ["prompt-a", "prompt-a", "prompt-b", "prompt-b"]

    loss = regularizer.compute_regularization(
        log_probs=log_probs,
        ref_log_probs=ref_log_probs,
        rewards=rewards,
        mask=mask,
        uid=uid,
        rollout_n=2,
    )

    expected = torch.stack(
        [
            -F.logsigmoid(torch.tensor(1.0)),
            -F.logsigmoid(torch.tensor(-20.0)),
        ]
    ).mean()
    assert torch.allclose(loss, expected)


def test_preference_regularizer_rejects_partial_uid_group() -> None:
    regularizer = PreferenceRegularizer(beta_dpo=1.0, delta_reward=0.0)
    log_probs = torch.zeros((3, 1))
    ref_log_probs = torch.zeros_like(log_probs)
    rewards = torch.tensor([1.0, 0.0, 2.0])
    mask = torch.ones_like(log_probs)

    with pytest.raises(ValueError, match="complete rollout groups"):
        regularizer.compute_regularization(
            log_probs=log_probs,
            ref_log_probs=ref_log_probs,
            rewards=rewards,
            mask=mask,
            uid=["prompt-a", "prompt-a", "prompt-b"],
            rollout_n=2,
        )