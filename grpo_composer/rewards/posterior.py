"""Posterior-GRPO reward scorer for veRL custom_reward_function hooks.

The scorer emits the three component channels consumed by the posterior reward
transform:

    R = R_format + R_outcome + R_outcome * R_thinking

``R_thinking`` can be disabled, read from precomputed metadata, computed with a
simple heuristic, or delegated to a user-provided callable/model wrapper.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import math
import re
from pathlib import Path
from typing import Any, Callable

from grpo_composer.rewards.dra_math import _accuracy_reward


_THINK_RE = re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*([\s\S]*?)\s*</answer>", re.IGNORECASE)


def _extract_tag(text: str, pattern: re.Pattern[str]) -> str:
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def _format_reward(text: str, mode: str) -> float:
    mode = str(mode).strip().lower()
    think_count = len(_THINK_RE.findall(text))
    answer_count = len(_ANSWER_RE.findall(text))
    if mode in {"think_answer_tags", "strict"}:
        return 1.0 if think_count == 1 and answer_count == 1 and text.lower().find("</think>") < text.lower().find("<answer>") else 0.0
    if mode in {"loose", "loose_think_answer"}:
        lowered = text.lower()
        return 1.0 if "<think>" in lowered and "</think>" in lowered and "<answer>" in lowered and "</answer>" in lowered else 0.0
    if mode in {"none", "disabled"}:
        return 0.0
    raise ValueError(f"Unknown posterior format_mode={mode!r}")


def _extra_lookup(extra_info: dict[str, Any] | None, names: tuple[str, ...]) -> Any:
    if not isinstance(extra_info, dict):
        return None
    for name in names:
        if name in extra_info:
            return extra_info[name]
    rollout_scores = extra_info.get("rollout_reward_scores")
    if isinstance(rollout_scores, dict):
        for name in names:
            if name in rollout_scores:
                return rollout_scores[name]
    return None


def _to_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric/bool-like, got {value!r}") from exc


def _clamp01(value: float) -> float:
    if math.isnan(value):
        return 0.0
    return min(max(float(value), 0.0), 1.0)


def _load_callable(path: str) -> Callable[..., Any]:
    if not path:
        raise ValueError("thinking_model_path must be provided when thinking_mode='model'")
    module_path, sep, attr = path.partition(":")
    if not sep or not attr:
        raise ValueError("thinking_model_path must be '<module-or-file>:<callable>'")

    if module_path.endswith(".py") or Path(module_path).exists():
        file_path = Path(module_path).expanduser().resolve()
        spec = importlib.util.spec_from_file_location("posterior_thinking_model", file_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Could not import thinking model file {file_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_path)

    fn = getattr(module, attr, None)
    if not callable(fn):
        raise ValueError(f"thinking_model_path target {path!r} is not callable")
    return fn


def _call_thinking_model(fn: Callable[..., Any], call_kwargs: dict[str, Any]) -> Any:
    try:
        signature = inspect.signature(fn)
        accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
        if accepts_kwargs:
            return fn(**call_kwargs)
        filtered = {key: value for key, value in call_kwargs.items() if key in signature.parameters}
        return fn(**filtered)
    except (TypeError, ValueError):
        return fn(
            prompt=call_kwargs["prompt"],
            reasoning=call_kwargs["reasoning"],
            solution_str=call_kwargs["solution_str"],
            extra_info=call_kwargs["extra_info"],
        )


def _heuristic_thinking_reward(reasoning: str, *, target_chars: int = 600) -> float:
    text = reasoning.strip()
    if not text:
        return 0.0
    target_chars = max(int(target_chars), 1)
    length_score = min(len(text) / float(target_chars), 1.0)
    structure_markers = sum(marker in text.lower() for marker in ("because", "therefore", "first", "then", "so"))
    structure_score = min(structure_markers / 3.0, 1.0)
    repetition_penalty = 0.25 if len(set(text.split())) < max(4, len(text.split()) // 5) else 0.0
    return _clamp01(0.7 * length_score + 0.3 * structure_score - repetition_penalty)


def _resolve_outcome_reward(
    *,
    mode: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None,
    tol: float,
) -> float:
    mode = str(mode).strip().lower()
    if mode in {"auto", "math"}:
        _, correctness = _accuracy_reward(solution_str, ground_truth, tol)
        return float(correctness)
    if mode in {"precomputed", "code_precomputed"}:
        value = _extra_lookup(extra_info, ("composer_outcome_rewards", "outcome_reward", "code_passed", "passed", "test_passed"))
        if value is None:
            raise ValueError("outcome_mode='precomputed' requires outcome_reward/code_passed in extra_info")
        return 1.0 if _to_float(value, name="outcome_reward") > 0 else 0.0
    if mode == "code":
        value = _extra_lookup(extra_info, ("composer_outcome_rewards", "outcome_reward", "code_passed", "passed", "test_passed"))
        if value is not None:
            return 1.0 if _to_float(value, name="outcome_reward") > 0 else 0.0
        raise ValueError(
            "outcome_mode='code' requires a safe code verifier or precomputed code_passed/test_passed in extra_info. "
            "Use outcome_mode='precomputed' until a sandbox verifier is configured."
        )
    raise ValueError(f"Unknown posterior outcome_mode={mode!r}")


def _resolve_thinking_reward(
    *,
    mode: str,
    prompt: str,
    reasoning: str,
    solution_str: str,
    extra_info: dict[str, Any] | None,
    thinking_model_path: str | None,
    thinking_model_dir: str | None,
    thinking_model_device: str,
    thinking_model_max_length: int,
    heuristic_target_chars: int,
) -> float:
    mode = str(mode).strip().lower()
    if mode in {"zero", "none", "disabled"}:
        return 0.0
    if mode == "heuristic":
        return _heuristic_thinking_reward(reasoning, target_chars=heuristic_target_chars)
    if mode == "precomputed":
        value = _extra_lookup(extra_info, ("composer_thinking_rewards", "thinking_reward", "process_reward", "reasoning_reward"))
        if value is None:
            raise ValueError("thinking_mode='precomputed' requires thinking_reward/process_reward in extra_info")
        return _clamp01(_to_float(value, name="thinking_reward"))
    if mode == "model":
        fn = _load_callable(str(thinking_model_path or ""))
        value = _call_thinking_model(
            fn,
            {
                "prompt": prompt,
                "reasoning": reasoning,
                "solution_str": solution_str,
                "extra_info": extra_info or {},
                "thinking_model_dir": thinking_model_dir,
                "model_dir": thinking_model_dir,
                "device": thinking_model_device,
                "max_length": thinking_model_max_length,
            },
        )
        if isinstance(value, dict):
            value = value.get("score", value.get("thinking_reward"))
        return _clamp01(_to_float(value, name="thinking_model score"))
    raise ValueError(f"Unknown posterior thinking_mode={mode!r}")


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    *,
    format_mode: str = "think_answer_tags",
    outcome_mode: str = "math",
    thinking_mode: str = "zero",
    thinking_model_path: str | None = None,
    thinking_model_dir: str | None = "models/posterior_thinking_reward",
    thinking_model_device: str = "auto",
    thinking_model_max_length: int = 2048,
    heuristic_target_chars: int = 600,
    tol: float = 1e-3,
    **_: Any,
) -> dict[str, float]:
    """Compute Posterior-GRPO component rewards for veRL."""

    del data_source
    text = solution_str.strip()
    reasoning = _extract_tag(text, _THINK_RE)
    prompt = ""
    if isinstance(extra_info, dict):
        prompt = str(extra_info.get("question") or extra_info.get("prompt") or extra_info.get("problem") or "")

    format_reward = _format_reward(text, format_mode)
    outcome_reward = _resolve_outcome_reward(
        mode=outcome_mode,
        solution_str=text,
        ground_truth=ground_truth,
        extra_info=extra_info,
        tol=tol,
    )
    thinking_reward = _resolve_thinking_reward(
        mode=thinking_mode,
        prompt=prompt,
        reasoning=reasoning,
        solution_str=text,
        extra_info=extra_info,
        thinking_model_path=thinking_model_path,
        thinking_model_dir=thinking_model_dir,
        thinking_model_device=thinking_model_device,
        thinking_model_max_length=thinking_model_max_length,
        heuristic_target_chars=heuristic_target_chars,
    )
    score = format_reward + outcome_reward + outcome_reward * thinking_reward

    return {
        "score": float(score),
        "composer_format_rewards": float(format_reward),
        "composer_outcome_rewards": float(outcome_reward),
        "composer_thinking_rewards": float(thinking_reward),
        "posterior_format_reward": float(format_reward),
        "posterior_outcome_reward": float(outcome_reward),
        "posterior_thinking_reward": float(thinking_reward),
    }