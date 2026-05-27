from __future__ import annotations

from pathlib import Path

import sys

import pytest
import torch

from grpo_composer.integrations.verl.rewards_registry import _apply_posterior_reward_transform
from grpo_composer.rewards.posterior import compute_score


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prepare_dataset as pd


class _Data:
    def __init__(self, *, response_mask: torch.Tensor, non_tensor_batch: dict | None = None) -> None:
        self.batch = {"response_mask": response_mask}
        self.non_tensor_batch = non_tensor_batch or {}


class _Config(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def test_posterior_score_zero_thinking_math_outcome() -> None:
    result = compute_score(
        data_source="posterior_math",
        solution_str="<think>We solve it carefully.</think><answer>\\boxed{42}</answer>",
        ground_truth="42",
        outcome_mode="math",
        thinking_mode="zero",
    )

    assert result["composer_format_rewards"] == 1.0
    assert result["composer_outcome_rewards"] == 1.0
    assert result["composer_thinking_rewards"] == 0.0
    assert result["score"] == 2.0


def test_posterior_score_gates_thinking_when_outcome_is_wrong() -> None:
    result = compute_score(
        data_source="posterior_math",
        solution_str="<think>First, therefore, because this reasoning is long enough.</think><answer>\\boxed{5}</answer>",
        ground_truth="42",
        outcome_mode="math",
        thinking_mode="heuristic",
    )

    assert result["composer_format_rewards"] == 1.0
    assert result["composer_outcome_rewards"] == 0.0
    assert result["composer_thinking_rewards"] > 0.0
    assert result["score"] == 1.0


def test_posterior_score_passes_model_dir_to_thinking_callable(tmp_path: Path) -> None:
    scorer_path = tmp_path / "thinking_scorer.py"
    scorer_path.write_text(
        "def score_reasoning(prompt, reasoning, thinking_model_dir=None, **kwargs):\n"
        "    assert thinking_model_dir == 'models/posterior_thinking_reward'\n"
        "    assert 'carefully' in reasoning\n"
        "    return {'score': 0.25}\n",
        encoding="utf-8",
    )

    result = compute_score(
        data_source="posterior_math",
        solution_str="<think>We solve it carefully.</think><answer>\\boxed{42}</answer>",
        ground_truth="42",
        outcome_mode="math",
        thinking_mode="model",
        thinking_model_path=f"{scorer_path}:score_reasoning",
        thinking_model_dir="models/posterior_thinking_reward",
    )

    assert result["composer_thinking_rewards"] == 0.25
    assert result["score"] == 2.25


def test_posterior_transform_requires_component_channels() -> None:
    data = _Data(response_mask=torch.ones((2, 3)))

    with pytest.raises(ValueError, match="required posterior reward channels"):
        _apply_posterior_reward_transform(data, _Config(posterior_strict=True))


def test_posterior_transform_writes_composite_sequence_reward() -> None:
    data = _Data(
        response_mask=torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]),
        non_tensor_batch={
            "composer_format_rewards": torch.tensor([1.0, 1.0]),
            "composer_outcome_rewards": torch.tensor([1.0, 0.0]),
            "composer_thinking_rewards": torch.tensor([0.5, 0.9]),
        },
    )

    _apply_posterior_reward_transform(data, _Config(posterior_strict=True))

    assert torch.allclose(data.batch["composer_sequence_rewards"], torch.tensor([2.5, 1.0]))
    assert torch.allclose(data.batch["token_level_rewards"][0], torch.tensor([1.25, 1.25, 0.0]))
    assert torch.allclose(data.batch["token_level_rewards"][1], torch.tensor([1.0 / 3.0] * 3))


def test_posterior_prompt_requires_think_and_answer_tags() -> None:
    prompt = pd._posterior_system_prompt()

    assert "<think>" in prompt
    assert "</think>" in prompt
    assert "<answer>" in prompt
    assert "</answer>" in prompt
    assert "\\boxed{}" in prompt