"""AMIR-style XML reward scorer for veRL custom reward hooks."""

from __future__ import annotations

import math
import re
from typing import Any


_ANSWER_RE = re.compile(r"<answer>\s*([\s\S]*?)\s*</answer>", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"<confidence>\s*([0-9]*\.?[0-9]+)\s*</confidence>", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z_])[-+]?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![A-Za-z_])"
)
_BOXED_RE = re.compile(r"\\boxed\s*\{\s*([^{}]+?)\s*\}", re.DOTALL)
_STRICT_XML_RE = re.compile(
    r"^<think>\s*[\s\S]*?\s*</think>\s*<answer>\s*[\s\S]*?\s*</answer>\s*$",
    re.DOTALL,
)
_STRICT_CALIBRATED_XML_RE = re.compile(
    r"^<think>\s*[\s\S]*?\s*</think>\s*"
    r"<answer>\s*[\s\S]*?\s*</answer>\s*"
    r"<analysis>\s*[\s\S]*?\s*</analysis>\s*"
    r"<confidence>\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\s*</confidence>\s*$",
    re.DOTALL,
)


def _extract_answer_block(text: str) -> str:
    match = _ANSWER_RE.search(text)
    return match.group(1).strip() if match else ""


def _parse_float(text: Any) -> float | None:
    try:
        return float(str(text).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _extract_numeric(text: str) -> float | None:
    boxed_matches = list(_BOXED_RE.finditer(text))
    if boxed_matches:
        boxed_text = boxed_matches[-1].group(1)
        number = _NUMBER_RE.search(boxed_text)
        if number:
            parsed = _parse_float(number.group(0))
            if parsed is not None:
                return parsed

    number_matches = list(_NUMBER_RE.finditer(text))
    if not number_matches:
        return None
    return _parse_float(number_matches[-1].group(0))


def _extract_confidence(text: str) -> float:
    match = _CONFIDENCE_RE.search(text)
    if not match:
        return 0.5
    parsed = _parse_float(match.group(1))
    if parsed is None:
        return 0.5
    return max(0.0, min(parsed, 1.0))


def _xml_count_reward(text: str) -> float:
    score = 0.0
    for tag in ("think", "answer", "analysis", "confidence"):
        if text.count(f"<{tag}>") == 1:
            score += 0.025
        if text.count(f"</{tag}>") == 1:
            score += 0.025

    if text.count("</confidence>") == 1:
        trailing = text.split("</confidence>", 1)[1].strip()
        if trailing:
            score -= min(len(trailing) * 0.001, 0.1)
    return score


def _correctness_reward(solution_str: str, ground_truth: Any, tol: float) -> tuple[float, float]:
    answer_text = _extract_answer_block(solution_str) or solution_str
    prediction = _extract_numeric(answer_text)
    target = _parse_float(ground_truth)

    if prediction is not None and target is not None:
        is_correct = math.isclose(prediction, target, rel_tol=tol, abs_tol=tol)
    else:
        predicted_text = answer_text.strip().lower()
        target_text = str(ground_truth).strip().lower()
        is_correct = bool(predicted_text) and predicted_text == target_text

    return (2.0 if is_correct else 0.0), (1.0 if is_correct else 0.0)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    *,
    calibration: bool = False,
    correctness_weight: float = 1.0,
    strict_format_weight: float = 1.0,
    xml_weight: float = 1.0,
    int_weight: float = 1.0,
    brier_weight: float = 1.0,
    tol: float = 1e-3,
    **_: Any,
) -> dict[str, float]:
    """Compute an AMIR-style scalar reward and expose component rewards.

    veRL calls this through ``custom_reward_function`` with the decoded model
    response as ``solution_str`` and the parquet ground truth as
    ``ground_truth``.
    """

    del data_source, extra_info

    text = solution_str.strip()
    answer_text = _extract_answer_block(text) or text
    correctness, correctness_binary = _correctness_reward(text, ground_truth, tol)
    int_reward = 0.2 if _extract_numeric(answer_text) is not None else 0.0
    xml_reward = _xml_count_reward(text)

    if calibration:
        strict_format = 0.5 if _STRICT_CALIBRATED_XML_RE.match(text) else 0.0
        confidence = _extract_confidence(text)
        brier_reward = 1.0 - (confidence - correctness_binary) ** 2
    else:
        strict_format = 0.5 if _STRICT_XML_RE.match(text) else 0.0
        confidence = 0.5
        brier_reward = 0.0

    total = (
        correctness_weight * correctness
        + strict_format_weight * strict_format
        + xml_weight * xml_reward
        + int_weight * int_reward
        + brier_weight * brier_reward
    )

    return {
        "score": float(total),
        "acc": float(correctness_binary),
        "composer_correctness": float(correctness_binary),
        "amir_correctness_reward": float(correctness),
        "amir_format_reward": float(strict_format),
        "amir_xml_reward": float(xml_reward),
        "amir_int_reward": float(int_reward),
        "amir_brier_reward": float(brier_reward),
        "amir_confidence": float(confidence),
    }