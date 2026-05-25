from __future__ import annotations

import torch

from grpo_composer.core.aggregation.group_learnable import GroupLearnableAggregation


def _expected_group_weighted_loss(lengths: torch.Tensor, uid: list[str], lambda_: float, r: float) -> torch.Tensor:
    weights = torch.ones_like(lengths)
    for group_id in sorted(set(uid)):
        indices = torch.tensor([idx for idx, value in enumerate(uid) if value == group_id], dtype=torch.long)
        group_lengths = lengths.index_select(0, indices)
        group_mean = group_lengths.mean()
        group_std = group_lengths.std(unbiased=False).clamp_min(1e-8)
        z = (group_lengths - group_mean) / group_std
        h = (1.0 + r * z).clamp_min(1e-6)
        g = torch.pow(h, torch.tensor(lambda_, dtype=torch.float32))
        weights[indices] = float(len(indices)) * torch.softmax(g, dim=0)
    return (weights * lengths).sum() / lengths.sum()


def test_group_learnable_aggregation_preserves_uid_groups() -> None:
    mask = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    loss_mat = torch.ones_like(mask)
    uid = ["prompt-a", "prompt-a", "prompt-b", "prompt-b"]
    lambda_value = 1.0
    r_value = 0.1
    module = GroupLearnableAggregation(lambda_=lambda_value, r=r_value, learnable=False)

    actual = module.aggregate(loss_mat, mask, composer_uid=uid)

    expected = _expected_group_weighted_loss(
        lengths=mask.sum(dim=-1),
        uid=uid,
        lambda_=lambda_value,
        r=r_value,
    )
    global_group = module.aggregate(loss_mat, mask)

    assert torch.allclose(actual, expected)
    assert not torch.allclose(actual, global_group)