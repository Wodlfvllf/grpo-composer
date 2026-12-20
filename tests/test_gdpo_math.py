from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from omegaconf import OmegaConf
from verl import DataProto

from grpo_composer.core.advantages.decoupled import DecoupledAdvantageFunction
from grpo_composer.integrations.verl.entrypoint import _configure_gdpo_length
from grpo_composer.integrations.verl.trainer import (
    _gdpo_filter_values,
    _varying_prompt_uids,
    composer_compute_advantage,
)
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


@pytest.mark.parametrize("source,response,truth,expected", [
    ("openai/gsm8k", "#### 1001", "1000", 0),
    ("openai/gsm8k", "Intermediate value: 42", "42", 0),
    ("openai/gsm8k", "work\n#### 42", "42", 1),
    ("lighteval/MATH", r"\boxed{\frac{1}{2}}", "2", 0),
    ("lighteval/MATH", r"\boxed{\frac{1}{2}}", r"\frac{1}{2}", 1),
    ("math_dapo", "Answer: 42", "42", 1),
    ("math_dapo", "Answer: 41", "42", 0),
])
def test_gdpo_dataset_correctness(source, response, truth, expected):
    result = compute_score(source, response, truth)
    assert result["score"] == result["acc"] == result["composer_correctness"] == expected


def test_gdpo_smoke_budget_and_explicit_limit():
    cfg = OmegaConf.create({
        "composer": {"multi_reward_source": "gdpo_math", "gdpo_length_limit": 665},
        "data": {"max_response_length": 512},
    })
    _configure_gdpo_length(cfg)
    assert cfg.composer.gdpo_length_limit == 332
    cfg.composer.gdpo_length_limit = 260
    _configure_gdpo_length(cfg)
    assert cfg.composer.gdpo_length_limit == 260


def test_gdpo_filter_refill_and_advantages():
    recipe = yaml.safe_load((Path(__file__).parents[1] / "configs/papers/gdpo.yaml").read_text())
    cfg = {**recipe["composer"], "gdpo_length_limit": 3}
    uids = np.repeat(["length", "wrong", "mixed", "equal"], 4)
    correct = torch.tensor([1.] * 4 + [0.] * 4 + [1., 0., 1., 0.] + [1.] * 4)
    lengths = torch.tensor([3, 4, 2, 5] * 3 + [3] * 4)
    mask = torch.arange(5) < lengths[:, None]
    scores = torch.zeros_like(mask, dtype=torch.float32)
    scores[torch.arange(16), lengths - 1] = correct
    data = DataProto.from_dict(
        tensors={"response_mask": mask, "token_level_scores": scores, "token_level_rewards": scores},
        non_tensors={"uid": uids, "composer_correctness": correct.numpy()},
    )
    parts = []
    for raw in (data[:8], data[8:]):
        ids = raw.non_tensor_batch["uid"]
        values = _gdpo_filter_values(raw, cfg)
        keep = _varying_prompt_uids(ids, values)
        parts.append(raw[np.flatnonzero(np.isin(ids, keep)).tolist()])
    metrics = {}
    kept = composer_compute_advantage(
        DataProto.concat(parts), "decoupled_grpo", num_repeat=4, config=cfg, metrics=metrics
    )
    assert kept.non_tensor_batch["uid"].tolist() == ["length"] * 4 + ["mixed"] * 4
    assert kept.batch["token_level_scores"].sum(-1).tolist() == [1, 1, 1, 1, 1, 0, 1, 0]
    assert kept.batch["token_level_rewards"].sum(-1).tolist() == [2, 1, 2, 1, 2, 0, 2, 0]
    expected = torch.tensor([1., -1., 1., -1., 2., -2., 2., -2.])
    expected /= expected.std()
    torch.testing.assert_close(kept.batch["advantages"], expected[:, None] * kept.batch["response_mask"])
    assert metrics["gdpo/length_only_group_ratio"] == 0.5
    assert metrics["gdpo/length_exceed_ratio"] == 0.5
    assert metrics["gdpo/correctness_reward_mean"] == 0.75
    assert metrics["gdpo/length_reward_mean"] == 0.5
    assert metrics["gdpo/reward_correlation"] == pytest.approx(1 / np.sqrt(3))
    assert _varying_prompt_uids(uids, _gdpo_filter_values(data, {**cfg, "multi_reward_weights": [1, 0]})) == ["mixed"]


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