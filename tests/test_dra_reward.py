from __future__ import annotations

import torch

from grpo_composer.core.rewards.diversity_adjusted import DiversityAdjustedRewardCalculator
from grpo_composer.rewards.dra_math import compute_score


def test_dra_math_reward_combines_format_and_cosine_correctness() -> None:
    response = "<think>work\n</think>\n<answer>\\boxed{42}</answer>"

    result = compute_score(
        data_source="math",
        solution_str=response,
        ground_truth="42",
        reward_components={"format": 1.0, "cosine": 2.0},
        cosine_max_len=1000,
    )

    assert result["composer_correctness"] == 1.0
    assert result["dra_format_reward"] == 1.0
    assert result["dra_cosine_reward"] > 0.5
    assert result["score"] == result["dra_format_reward"] + 2.0 * result["dra_cosine_reward"]


def test_dra_math_reward_can_use_accuracy_component() -> None:
    result = compute_score(
        data_source="math",
        solution_str="Final answer: \\boxed{7}",
        ground_truth="7",
        reward_components={"accuracy": 2.0},
    )

    assert result["composer_correctness"] == 1.0
    assert result["dra_accuracy_reward"] == 1.0
    assert result["score"] == 2.0


def test_dra_diversity_adjustment_exposes_weights_and_smi() -> None:
    rewards = torch.tensor([[2.0, 2.0]])
    embeddings = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    calculator = DiversityAdjustedRewardCalculator(rewards=rewards, embedding=embeddings, epsilon=0.0)

    adjusted, weights, smi = calculator.compute_adjustment()

    assert torch.allclose(smi, torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(weights, torch.tensor([[0.5, 0.5]]))
    assert torch.allclose(adjusted, torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(calculator.compute_rewards(), adjusted)


def test_dra_orthogonal_completions_preserve_rewards() -> None:
    rewards = torch.tensor([[2.0, 1.0], [1.0, 0.0]])
    embeddings = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
    ])
    calculator = DiversityAdjustedRewardCalculator(rewards=rewards, embedding=embeddings, epsilon=0.0)

    adjusted, weights, smi = calculator.compute_adjustment()

    assert torch.allclose(smi, torch.zeros_like(rewards))
    assert torch.allclose(weights, torch.ones_like(rewards))
    assert torch.allclose(adjusted, rewards)
    assert torch.allclose(calculator.compute_rewards(), adjusted)