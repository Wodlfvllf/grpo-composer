"""Default loader for Posterior-GRPO thinking reward models.

Users can place a Hugging Face sequence-classification reward model under
``models/posterior_thinking_reward`` or pass ``thinking_model_dir`` in YAML.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


_CACHE: dict[tuple[str, str], tuple[Any, Any, torch.device]] = {}


def _resolve_model_dir(model_dir: str | None) -> Path:
    raw = model_dir or os.environ.get("POSTERIOR_THINKING_MODEL_DIR") or "models/posterior_thinking_reward"
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(
            "Posterior thinking reward model directory not found: "
            f"{path}. Place a Hugging Face reward model under models/posterior_thinking_reward, "
            "set POSTERIOR_THINKING_MODEL_DIR, or configure custom_reward_function.reward_kwargs.thinking_model_dir."
        )
    return path.resolve()


def _resolve_device(device: str) -> torch.device:
    requested = str(device or "auto").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _load_model(model_dir: str | None, device: str):
    path = _resolve_model_dir(model_dir)
    resolved_device = _resolve_device(device)
    key = (str(path), str(resolved_device))
    if key in _CACHE:
        return _CACHE[key]

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "thinking_mode='model' requires transformers to load the default posterior thinking model."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), trust_remote_code=True)
    model.to(resolved_device)
    model.eval()
    _CACHE[key] = (tokenizer, model, resolved_device)
    return _CACHE[key]


def _score_from_logits(logits: torch.Tensor) -> float:
    logits = logits.detach().float().view(-1)
    if logits.numel() == 1:
        return float(torch.sigmoid(logits[0]).item())
    probs = torch.softmax(logits, dim=-1)
    return float(probs[-1].item())


def score_reasoning(
    *,
    prompt: str,
    reasoning: str,
    solution_str: str = "",
    extra_info: dict[str, Any] | None = None,
    thinking_model_dir: str | None = None,
    model_dir: str | None = None,
    device: str = "auto",
    max_length: int = 2048,
    **_: Any,
) -> dict[str, float]:
    """Score a reasoning trace with a local sequence-classification reward model."""

    del solution_str, extra_info
    tokenizer, model, resolved_device = _load_model(thinking_model_dir or model_dir, device)
    text = f"Problem:\n{prompt}\n\nReasoning:\n{reasoning}" if prompt else reasoning
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max(1, int(max_length)),
    )
    encoded = {key: value.to(resolved_device) for key, value in encoded.items()}
    with torch.no_grad():
        output = model(**encoded)
    return {"score": _score_from_logits(output.logits)}