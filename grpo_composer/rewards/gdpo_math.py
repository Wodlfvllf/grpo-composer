"""GDPO math reward scorer for veRL custom reward hooks."""

from __future__ import annotations

from typing import Any

from verl.utils.reward_score import default_compute_score


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, float]:
    """Compute correctness and expose it for GDPO multi-reward construction.

    The length channel is computed later inside the composer multi_reward
    transform from response_mask, because veRL's reward hook receives decoded
    text rather than token counts.
    """

    source = {"gsm8k": "openai/gsm8k", "math": "lighteval/MATH", "dapo_math_17k": "math_dapo"}.get(
        data_source, data_source
    )
    result = default_compute_score(source, solution_str, str(ground_truth), extra_info=extra_info)
    # DAPO returns a signed score alongside binary accuracy.
    correctness = float(result["acc"] if isinstance(result, dict) else result)
    if correctness not in (0.0, 1.0):
        raise ValueError(f"GDPO requires binary correctness, got {correctness} for {source}")
    return {
        "score": correctness,
        "acc": correctness,
        "composer_correctness": correctness,
        "gdpo_correctness_reward": correctness,
    }