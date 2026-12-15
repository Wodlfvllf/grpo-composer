"""DRA-GRPO math reward scorer for veRL custom reward hooks."""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any


_BOXED_PREFIX = "\\boxed{"
_ANSWER_RE = re.compile(r"<answer>\s*([\s\S]*?)\s*</answer>", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z_])[-+]?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![A-Za-z_])"
)


def _last_boxed(text: str) -> str | None:
    idx = text.rfind(_BOXED_PREFIX)
    if idx < 0:
        return None
    pos = idx + len(_BOXED_PREFIX)
    depth = 1
    while pos < len(text) and depth > 0:
        char = text[pos]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[idx + len(_BOXED_PREFIX) : pos - 1]


def _answer_region(text: str) -> str:
    match = _ANSWER_RE.search(text)
    return match.group(1).strip() if match else text


def _normalize_answer(text: Any) -> str:
    value = str(text or "").strip()
    boxed = _last_boxed(value)
    if boxed is not None:
        value = boxed

    value = value.strip().strip("$ ")
    replacements = {
        "\\left": "",
        "\\right": "",
        "\\,": "",
        "\\!": "",
        "\\;": "",
        "\\ ": "",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    value = re.sub(r"\s+", "", value)
    return value.lower()


def _parse_float(text: Any) -> float | None:
    try:
        return float(str(text).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _extract_numeric(text: str) -> float | None:
    boxed = _last_boxed(text)
    search_text = boxed if boxed is not None else text
    matches = list(_NUMBER_RE.finditer(search_text))
    if not matches:
        return None
    return _parse_float(matches[-1].group(0))


def _accuracy_reward(solution_str: str, ground_truth: Any, tol: float) -> tuple[float, float]:
    answer_text = _answer_region(solution_str)
    prediction_num = _extract_numeric(answer_text)
    target_num = _parse_float(ground_truth)

    if prediction_num is not None and target_num is not None:
        correct = math.isclose(prediction_num, target_num, rel_tol=tol, abs_tol=tol)
    else:
        correct = _normalize_answer(answer_text) == _normalize_answer(ground_truth)

    return (1.0 if correct else 0.0), (1.0 if correct else 0.0)


def _format_reward(text: str, mode: str) -> float:
    mode = str(mode).lower()
    if mode == "think_close":
        return 1.0 if text.count("\n</think>\n") == 1 else 0.0
    if mode == "loose_think_close":
        return 1.0 if text.lower().count("</think>") == 1 else 0.0
    if mode == "think_answer_tags":
        lowered = text.lower()
        return 1.0 if lowered.count("</think>") == 1 and lowered.count("</answer>") == 1 else 0.0
    raise ValueError(
        f"Unknown DRA format_mode={mode!r}. Expected one of: think_close, loose_think_close, think_answer_tags."
    )


def _cosine_scaled_reward(
    *,
    is_correct: bool,
    completion_length: int,
    max_len: int,
    min_value_wrong: float,
    max_value_wrong: float,
    min_value_correct: float,
    max_value_correct: float,
) -> float:
    max_len = max(1, int(max_len))
    progress = min(max(float(completion_length) / float(max_len), 0.0), 1.0)
    cosine = math.cos(progress * math.pi)

    if is_correct:
        min_value = min_value_correct
        max_value = max_value_correct
    else:
        min_value = max_value_wrong
        max_value = min_value_wrong

    return float(min_value + 0.5 * (max_value - min_value) * (1.0 + cosine))


def _coerce_components(value: Any) -> dict[str, float]:
    if value is None:
        return {"format": 1.0, "cosine": 2.0}
    if isinstance(value, Mapping):
        return {str(k): float(v) for k, v in value.items()}
    if isinstance(value, str):
        components: dict[str, float] = {}
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                key, raw_weight = item.split(":", 1)
                components[key.strip()] = float(raw_weight.strip())
            else:
                components[item] = 1.0
        return components
    raise ValueError(f"reward_components must be a mapping or comma-separated string, got {type(value)}")


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    *,
    reward_components: Any = None,
    accuracy_weight: float | None = None,
    format_weight: float | None = None,
    cosine_weight: float | None = None,
    format_mode: str = "think_close",
    tol: float = 1e-3,
    cosine_min_value_wrong: float = 0.0,
    cosine_max_value_wrong: float = -0.5,
    cosine_min_value_correct: float = 0.5,
    cosine_max_value_correct: float = 1.0,
    cosine_max_len: int = 1000,
    **_: Any,
) -> dict[str, float]:
    """Compute a DRA-style scalar reward and expose component rewards."""

    del data_source, extra_info

    text = solution_str.strip()
    accuracy_reward, correctness = _accuracy_reward(text, ground_truth, tol)
    format_reward = _format_reward(text, format_mode)
    cosine_reward = _cosine_scaled_reward(
        is_correct=bool(correctness > 0.5),
        completion_length=len(text),
        max_len=cosine_max_len,
        min_value_wrong=cosine_min_value_wrong,
        max_value_wrong=cosine_max_value_wrong,
        min_value_correct=cosine_min_value_correct,
        max_value_correct=cosine_max_value_correct,
    )

    components = _coerce_components(reward_components)
    if accuracy_weight is not None:
        components["accuracy"] = float(accuracy_weight)
    if format_weight is not None:
        components["format"] = float(format_weight)
    if cosine_weight is not None:
        components["cosine"] = float(cosine_weight)

    component_values = {
        "accuracy": accuracy_reward,
        "format": format_reward,
        "cosine": cosine_reward,
    }
    unknown = sorted(set(components) - set(component_values))
    if unknown:
        raise ValueError(f"Unknown DRA reward component(s): {unknown}. Expected accuracy, format, cosine.")

    total = sum(float(weight) * component_values[name] for name, weight in components.items())

    return {
        "score": float(total),
        "acc": float(correctness),
        "composer_correctness": float(correctness),
        "dra_accuracy_reward": float(accuracy_reward),
        "dra_format_reward": float(format_reward),
        "dra_cosine_reward": float(cosine_reward),
        "dra_completion_length": float(len(text)),
    }