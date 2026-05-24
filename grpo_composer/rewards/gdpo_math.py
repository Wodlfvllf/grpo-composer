"""GDPO math reward scorer for veRL custom reward hooks."""

from __future__ import annotations

from typing import Any

from grpo_composer.rewards.dra_math import _accuracy_reward


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    *,
    tol: float = 1e-3,
    **_: Any,
) -> dict[str, float]:
    """Compute correctness and expose it for GDPO multi-reward construction.

    The length channel is computed later inside the composer multi_reward
    transform from response_mask, because veRL's reward hook receives decoded
    text rather than token counts.
    """

    del data_source, extra_info

    correctness_reward, correctness_binary = _accuracy_reward(solution_str.strip(), ground_truth, tol)
    return {
        "score": float(correctness_reward),
        "composer_correctness": float(correctness_binary),
        "gdpo_correctness_reward": float(correctness_reward),
    }