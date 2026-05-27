from __future__ import annotations

import torch

from grpo_composer.core.advantages.multi_scale import MultiScaleAdvantageFunction


def test_multi_scale_full_group_scale_matches_group_normalization() -> None:
    rewards = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
    fn = MultiScaleAdvantageFunction(tau_min=4, num_scales=1, samples_per_scale=1, epsilon=1e-8)

    actual = fn.compute_advantages(rewards)

    expected = (rewards - rewards.mean(dim=1, keepdim=True)) / (
        rewards.std(dim=1, unbiased=False, keepdim=True) + 1e-8
    )
    assert torch.allclose(actual, expected)


def test_multi_scale_returns_one_advantage_per_response() -> None:
    rewards = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    fn = MultiScaleAdvantageFunction(tau_min=2, num_scales=3, samples_per_scale=4, epsilon=1e-8)

    actual = fn.compute_advantages(rewards)

    assert actual.shape == rewards.shape
    assert torch.isfinite(actual).all()


def test_multi_scale_pairwise_exact_when_sample_budget_covers_all_subgroups() -> None:
    rewards = torch.tensor([[0.0, 1.0, 3.0]])
    fn = MultiScaleAdvantageFunction(tau_min=2, num_scales=1, samples_per_scale=4, epsilon=1e-8)

    actual = fn.compute_advantages(rewards)

    expected = torch.tensor([[-1.0, 0.0, 1.0]])
    assert torch.allclose(actual, expected)