from __future__ import annotations

import torch

from grpo_composer.core.advantages.decoupled import DecoupledAdvantageFunction
from grpo_composer.rewards.gdpo_math import compute_score


def test_gdpo_math_reward_exposes_correctness() -> None:
    result = compute_score(
        data_source="math",
        solution_str="Reasoning... \\boxed{12}",
        ground_truth="12",
    )

    assert result["score"] == 1.0
    assert result["composer_correctness"] == 1.0
    assert result["gdpo_correctness_reward"] == 1.0


def test_decoupled_advantage_batch_norm_preserves_reward_distinctions() -> None:
    rewards = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0], [1.0, 1.0]],
        ]
    )

    advantages = DecoupledAdvantageFunction(eps=1e-6).compute_advantages(rewards)

    assert advantages.shape == (2, 2)
    assert advantages[1, 1] > advantages[0, 1]