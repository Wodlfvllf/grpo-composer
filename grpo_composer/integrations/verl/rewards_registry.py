"""Composer reward transform registry."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import os

import numpy as np
import torch

from grpo_composer.core.rewards.length_dependent import LengthDependentRewardCalculator
from grpo_composer.core.rewards.posterior_composite import PosteriorCompositeRewardCalculator
from grpo_composer.core.rewards.rank_enhanced import RankEnhancedRewardCalculator
from grpo_composer.core.rewards.rts_based import RTSRewardCalculator
from grpo_composer.core.rewards.unlikeliness import UnlikelinessRewardCalculator

from .utils import _cfg_get


_SENTENCE_ENCODER_CACHE: dict[tuple[str, str, str, bool], Any] = {}


def _maybe_get(data: Any, key: str):
    if hasattr(data, "batch") and key in data.batch.keys():
        return data.batch[key]
    if hasattr(data, "non_tensor_batch") and key in data.non_tensor_batch:
        return data.non_tensor_batch[key]
    return None


def _set_batch_tensor(data: Any, key: str, value: torch.Tensor) -> None:
    if not hasattr(data, "batch"):
        raise ValueError("Data object missing `batch` for tensor assignment")
    data.batch[key] = value


def _get_uid_groups(data: Any, batch_size: int) -> dict[Any, list[int]]:
    uid = None
    if hasattr(data, "non_tensor_batch") and "uid" in data.non_tensor_batch:
        uid = data.non_tensor_batch["uid"]
    elif hasattr(data, "batch") and "uid" in data.batch.keys():
        uid = data.batch["uid"]

    if uid is None:
        return {i: [i] for i in range(batch_size)}

    if isinstance(uid, torch.Tensor):
        uid_arr = uid.detach().cpu().numpy()
    else:
        uid_arr = np.asarray(uid)

    if uid_arr.ndim != 1 or uid_arr.shape[0] != batch_size:
        raise ValueError(f"uid must be shape (bs,), got {uid_arr.shape} for batch size {batch_size}")

    groups: dict[Any, list[int]] = defaultdict(list)
    for i, key in enumerate(uid_arr.tolist()):
        groups[key].append(i)
    return groups


def _sequence_rewards_from_token(token_level_rewards: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    return (token_level_rewards * response_mask).sum(dim=-1)


def _sequence_log_probs_from_token(log_probs: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    lengths = response_mask.sum(dim=-1).clamp(min=1)
    return (log_probs * response_mask).sum(dim=-1) / lengths


def _write_sequence_rewards_as_token_rewards(data: Any, sequence_rewards: torch.Tensor) -> None:
    response_mask = data.batch["response_mask"].to(dtype=sequence_rewards.dtype)
    lengths = response_mask.sum(dim=-1).clamp(min=1)
    token_level_rewards = sequence_rewards.unsqueeze(-1) * response_mask / lengths.unsqueeze(-1)
    _set_batch_tensor(data, "token_level_rewards", token_level_rewards)
    _set_batch_tensor(data, "composer_sequence_rewards", sequence_rewards)


def _to_sequence_tensor(value: Any, *, device: torch.device, dtype: torch.dtype, name: str) -> torch.Tensor:
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be torch.Tensor/np.ndarray, got {type(value)}")
    if value.ndim == 2 and value.shape[-1] == 1:
        value = value.squeeze(-1)
    if value.ndim != 1:
        raise ValueError(f"{name} must be a sequence tensor [B], got {tuple(value.shape)}")
    return value.to(device=device, dtype=dtype)


def _resolve_dra_reward_source(data: Any, sequence_rewards: torch.Tensor, config: Any) -> torch.Tensor:
    source = str(_cfg_get(config, "diversity_reward_source", "score")).strip().lower()
    aliases = {
        "score": "score",
        "sequence": "score",
        "sequence_reward": "score",
        "reward": "score",
        "correctness": "correctness",
        "accuracy": "dra_accuracy_reward",
        "format": "dra_format_reward",
        "cosine": "dra_cosine_reward",
    }
    resolved = aliases.get(source, source)

    if resolved == "score":
        return sequence_rewards
    if resolved == "correctness":
        return _resolve_sequence_correctness(data, sequence_rewards).to(dtype=sequence_rewards.dtype)

    value = _maybe_get(data, resolved)
    if value is None:
        composer_key = f"composer_{resolved}"
        value = _maybe_get(data, composer_key)
    if value is None:
        raise ValueError(
            f"DRA diversity_reward_source={source!r} resolved to {resolved!r}, but no matching reward extra info was found."
        )
    tensor = _to_sequence_tensor(value, device=sequence_rewards.device, dtype=sequence_rewards.dtype, name=resolved)
    if tensor.shape[0] != sequence_rewards.shape[0]:
        raise ValueError(
            f"DRA reward source {resolved!r} length mismatch: {tensor.shape[0]} vs {sequence_rewards.shape[0]}"
        )
    return tensor


def _decode_response_texts(data: Any, tokenizer: Any) -> list[str]:
    if tokenizer is None:
        raise ValueError("diversity_embedding_source='sentence_encoder' requires tokenizer for response decoding")
    responses = data.batch.get("responses", None)
    response_mask = data.batch.get("response_mask", None)
    if not isinstance(responses, torch.Tensor) or not isinstance(response_mask, torch.Tensor):
        raise ValueError("DRA sentence encoder requires tensor responses and response_mask")
    texts: list[str] = []
    for response_ids, mask in zip(responses, response_mask, strict=True):
        length = int(mask.sum().item())
        valid_ids = response_ids[:length].detach().cpu().tolist()
        texts.append(tokenizer.decode(valid_ids, skip_special_tokens=True))
    return texts


def _resolve_encoder_device(config: Any) -> str:
    requested = str(_cfg_get(config, "diversity_embedding_device", "auto")).strip().lower()
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_sentence_encoder(config: Any, device: str) -> Any:
    model_name = str(_cfg_get(config, "diversity_embedding_model", "jinaai/jina-embeddings-v2-small-en"))
    backend = str(_cfg_get(config, "diversity_embedding_backend", "auto")).strip().lower()
    trust_remote_code = bool(_cfg_get(config, "diversity_trust_remote_code", True))
    cache_key = (model_name, backend, device, trust_remote_code)
    if cache_key in _SENTENCE_ENCODER_CACHE:
        return _SENTENCE_ENCODER_CACHE[cache_key]

    errors: list[str] = []
    if backend in {"auto", "jina_auto", "transformers"}:
        try:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code)
            to_fn = getattr(model, "to", None)
            if callable(to_fn):
                model = to_fn(device)
            eval_fn = getattr(model, "eval", None)
            if callable(eval_fn):
                eval_fn()
            if not hasattr(model, "encode"):
                raise AttributeError(f"{model_name} does not expose an encode(...) method")
            _SENTENCE_ENCODER_CACHE[cache_key] = model
            return model
        except Exception as exc:  # pragma: no cover - depends on optional model packages
            errors.append(f"transformers AutoModel path failed: {exc!r}")

    if backend in {"auto", "sentence_transformers", "sentence-transformers"}:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, trust_remote_code=trust_remote_code, device=device)
            _SENTENCE_ENCODER_CACHE[cache_key] = model
            return model
        except Exception as exc:  # pragma: no cover - optional dependency
            errors.append(f"sentence-transformers path failed: {exc!r}")

    raise RuntimeError(
        "Could not load DRA sentence encoder. Install optional dependencies or use "
        "composer.diversity_embedding_source='actor_hidden'. Attempts: " + "; ".join(errors)
    )


def _encode_completion_texts(texts: list[str], config: Any) -> torch.Tensor:
    device = _resolve_encoder_device(config)
    model = _load_sentence_encoder(config, device)
    max_length = int(_cfg_get(config, "diversity_embedding_max_length", _cfg_get(config, "cosine_max_len", 3584)))
    batch_size = int(_cfg_get(config, "diversity_embedding_batch_size", 32))

    encode = getattr(model, "encode")
    attempts = [
        {"max_length": max_length, "device": device},
        {"max_length": max_length},
        {"max_tokens_per_text": max_length, "device": device},
        {"batch_size": batch_size, "convert_to_tensor": True, "show_progress_bar": False},
        {},
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            with torch.no_grad():
                embeddings = encode(texts, **kwargs)
            if isinstance(embeddings, np.ndarray):
                embeddings = torch.from_numpy(embeddings)
            if not isinstance(embeddings, torch.Tensor):
                embeddings = torch.as_tensor(embeddings)
            return embeddings.to(device=device, dtype=torch.float32)
        except TypeError as exc:
            last_error = exc
            continue
    raise RuntimeError(f"Sentence encoder encode(...) failed for supported signatures: {last_error!r}")


def _resolve_dra_embeddings(data: Any, config: Any, tokenizer: Any | None) -> torch.Tensor:
    source = str(_cfg_get(config, "diversity_embedding_source", "actor_hidden")).strip().lower()
    response_mask = data.batch["response_mask"]
    if source in {"sentence_encoder", "sentence-transformer", "sentence_transformer"}:
        texts = _decode_response_texts(data, tokenizer)
        return _encode_completion_texts(texts, config).to(device=response_mask.device)

    if source not in {"actor_hidden", "hidden_states"}:
        raise ValueError("diversity_embedding_source must be one of: sentence_encoder, actor_hidden")

    embeddings = _maybe_get(data, "response_hidden_states")
    if embeddings is None:
        embeddings = _maybe_get(data, "hidden_states")
    if embeddings is None:
        raise ValueError(
            "No hidden states found in the data. DRA-GRPO requires hidden states for actor_hidden similarity."
        )
    if embeddings.ndim == 3:
        mask = response_mask.unsqueeze(-1)
        return (embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    if embeddings.ndim == 2:
        return embeddings
    raise ValueError(
        f"Unexpected embedding rank for DRA-GRPO: {tuple(embeddings.shape)}. Expected (B,T,D) or (B,D)."
    )


def _resolve_sequence_correctness(data: Any, sequence_rewards: torch.Tensor) -> torch.Tensor:
    correctness = _maybe_get(data, "composer_correctness")
    if correctness is None:
        correctness = _maybe_get(data, "correctness")
    if correctness is None:
        correctness = (sequence_rewards > 0).float()

    if isinstance(correctness, np.ndarray):
        correctness = torch.from_numpy(correctness)

    if not isinstance(correctness, torch.Tensor):
        raise ValueError(f"correctness must be torch.Tensor/np.ndarray, got {type(correctness)}")

    if correctness.ndim == 2:
        correctness = correctness.float().mean(dim=-1)
    elif correctness.ndim != 1:
        raise ValueError(f"correctness must be 1D or 2D, got {correctness.shape}")

    if correctness.shape[0] != sequence_rewards.shape[0]:
        raise ValueError(
            f"correctness batch size mismatch: {correctness.shape[0]} vs {sequence_rewards.shape[0]}"
        )

    return (correctness > 0.5).float().to(device=sequence_rewards.device)


def _apply_unlikeliness_reward_transform(data: Any, config: Any) -> None:
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    old_log_probs = _maybe_get(data, "old_log_probs")
    if old_log_probs is None:
        return
    if old_log_probs.shape != token_level_rewards.shape:
        raise ValueError(
            f"old_log_probs shape must match token rewards: {old_log_probs.shape} vs {token_level_rewards.shape}"
        )

    sequence_rewards = _sequence_rewards_from_token(token_level_rewards, response_mask)
    sequence_correctness = _resolve_sequence_correctness(data, sequence_rewards)
    sequence_log_probs = _sequence_log_probs_from_token(old_log_probs, response_mask)
    beta_rank = float(_cfg_get(config, "unlikeliness_beta", 0.5))

    calculator = UnlikelinessRewardCalculator(beta_rank=beta_rank)
    adjusted = torch.zeros_like(sequence_rewards)
    groups = _get_uid_groups(data, sequence_rewards.shape[0])
    for indices in groups.values():
        idx = torch.tensor(indices, device=sequence_rewards.device, dtype=torch.long)
        grp_rewards = sequence_correctness[idx].unsqueeze(0)
        grp_log_probs = sequence_log_probs[idx].unsqueeze(0)
        grp_adjusted = calculator.compute_rewards(grp_rewards, grp_log_probs).squeeze(0)
        adjusted[idx] = grp_adjusted

    _write_sequence_rewards_as_token_rewards(data, adjusted)


def _apply_rank_enhanced_reward_transform(data: Any, config: Any) -> None:
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]

    sequence_rewards = _sequence_rewards_from_token(token_level_rewards, response_mask)
    sequence_correctness = _resolve_sequence_correctness(data, sequence_rewards)
    ranking_method = str(_cfg_get(config, "ranking_method", "weight"))
    ranking_tau = float(_cfg_get(config, "ranking_tau", 0.1))
    calculator = RankEnhancedRewardCalculator(tau=ranking_tau, ranking_method=ranking_method)

    rrm_ranks = _maybe_get(data, "rrm_ranks")
    if rrm_ranks is None:
        rrm_ranks = _maybe_get(data, "composer_rrm_ranks")

    ranks_tensor: torch.Tensor | None = None
    if rrm_ranks is not None:
        if isinstance(rrm_ranks, np.ndarray):
            rrm_ranks = torch.from_numpy(rrm_ranks)
        if not isinstance(rrm_ranks, torch.Tensor):
            raise ValueError(f"rrm_ranks must be tensor/np.ndarray, got {type(rrm_ranks)}")
        if rrm_ranks.ndim != 1 or rrm_ranks.shape[0] != sequence_rewards.shape[0]:
            raise ValueError(
                f"rrm_ranks must be shape ({sequence_rewards.shape[0]},), got {tuple(rrm_ranks.shape)}"
            )
        ranks_tensor = rrm_ranks.to(device=sequence_rewards.device, dtype=torch.float32)

    sequence_log_probs: torch.Tensor | None = None
    if ranks_tensor is None:
        old_log_probs = _maybe_get(data, "old_log_probs")
        if old_log_probs is None:
            return
        sequence_log_probs = _sequence_log_probs_from_token(old_log_probs, response_mask)

    adjusted = torch.zeros_like(sequence_rewards)
    groups = _get_uid_groups(data, sequence_rewards.shape[0])
    for indices in groups.values():
        idx = torch.tensor(indices, device=sequence_rewards.device, dtype=torch.long)
        grp_rewards = sequence_correctness[idx].unsqueeze(0)
        if ranks_tensor is not None:
            # Map explicit ranks into a monotone proxy so calculator preserves rank order.
            grp_log_probs = -ranks_tensor[idx].unsqueeze(0)
        else:
            grp_log_probs = sequence_log_probs[idx].unsqueeze(0)  # type: ignore[index]
        grp_adjusted = calculator.compute_rewards(grp_rewards, grp_log_probs).squeeze(0)
        adjusted[idx] = grp_adjusted

    # Preserve raw rule correctness before overwriting token_level_rewards with s_rank
    # so rank_enhanced_grpo advantage clipping uses true rule correctness (Paper Eq. 5).
    _set_batch_tensor(data, "composer_correctness", sequence_correctness)
    _write_sequence_rewards_as_token_rewards(data, adjusted)


def _apply_rts_reward_transform(data: Any, config: Any) -> None:
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]

    rts_scores = _maybe_get(data, "composer_rts_scores")
    if rts_scores is None:
        rts_scores = _maybe_get(data, "rts_scores")
    if rts_scores is None:
        return

    if isinstance(rts_scores, np.ndarray):
        rts_scores = torch.from_numpy(rts_scores)
    if not isinstance(rts_scores, torch.Tensor):
        raise ValueError(f"rts_scores must be tensor/np.ndarray, got {type(rts_scores)}")

    sequence_rewards = _sequence_rewards_from_token(token_level_rewards, response_mask)
    sequence_correctness = _resolve_sequence_correctness(data, sequence_rewards)

    if rts_scores.ndim == 2:
        rts_scores = rts_scores.float().mean(dim=-1)
    elif rts_scores.ndim != 1:
        raise ValueError(f"rts_scores must be 1D or 2D, got {rts_scores.shape}")
    if rts_scores.shape[0] != sequence_rewards.shape[0]:
        raise ValueError(f"rts_scores batch mismatch: {rts_scores.shape[0]} vs {sequence_rewards.shape[0]}")

    beta = float(_cfg_get(config, "rts_beta", 10.0))
    gamma = float(_cfg_get(config, "rts_gamma", 0.5))
    all_negative_only = bool(_cfg_get(config, "rts_all_negative_only", True))
    calculator = RTSRewardCalculator(beta=beta, gamma=gamma)

    adjusted = sequence_rewards.clone()
    groups = _get_uid_groups(data, sequence_rewards.shape[0])
    for indices in groups.values():
        idx = torch.tensor(indices, device=sequence_rewards.device, dtype=torch.long)
        grp_correctness = sequence_correctness[idx]
        if all_negative_only and bool((grp_correctness > 0.5).any().item()):
            continue
        grp_rts = rts_scores.to(device=sequence_rewards.device)[idx]
        grp_adj = calculator.compute_rewards(
            correctness=grp_correctness.unsqueeze(0),
            rts_scores=grp_rts.unsqueeze(0),
        ).squeeze(0)
        adjusted[idx] = grp_adj.to(dtype=adjusted.dtype)
    _write_sequence_rewards_as_token_rewards(data, adjusted)


def _apply_posterior_reward_transform(data: Any, config: Any) -> None:
    format_rewards = _maybe_get(data, "composer_format_rewards")
    outcome_rewards = _maybe_get(data, "composer_outcome_rewards")
    thinking_rewards = _maybe_get(data, "composer_thinking_rewards")
    if format_rewards is None or outcome_rewards is None or thinking_rewards is None:
        if bool(_cfg_get(config, "posterior_strict", True)):
            missing = [
                name
                for name, value in [
                    ("composer_format_rewards", format_rewards),
                    ("composer_outcome_rewards", outcome_rewards),
                    ("composer_thinking_rewards", thinking_rewards),
                ]
                if value is None
            ]
            raise ValueError(
                "composer.reward_pipeline includes 'posterior', but required posterior reward channels are missing: "
                + ", ".join(missing)
                + ". Use grpo_composer/rewards/posterior.py or provide these fields in reward_extra_info."
            )
        return

    tensors = []
    for name, value in [
        ("composer_format_rewards", format_rewards),
        ("composer_outcome_rewards", outcome_rewards),
        ("composer_thinking_rewards", thinking_rewards),
    ]:
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be tensor/np.ndarray, got {type(value)}")
        if value.ndim != 1:
            raise ValueError(f"{name} must be 1D sequence tensor, got {value.shape}")
        tensors.append(value)

    format_rewards_t, outcome_rewards_t, thinking_rewards_t = [
        t.to(dtype=torch.float32, device=data.batch["response_mask"].device) for t in tensors
    ]

    calculator = PosteriorCompositeRewardCalculator.from_precomputed(
        format_rewards=format_rewards_t,
        outcome_rewards=outcome_rewards_t,
        thinking_rewards=thinking_rewards_t,
    )
    adjusted = calculator.compute_rewards()
    _write_sequence_rewards_as_token_rewards(data, adjusted)


def _build_gdpo_channels(data: Any, config: Any) -> torch.Tensor:
    mask = data.batch["response_mask"]
    scores = _sequence_rewards_from_token(data.batch["token_level_rewards"], mask)
    correctness = _resolve_sequence_correctness(data, scores)
    lengths = mask.sum(dim=-1).to(dtype=scores.dtype)
    limit = float(_cfg_get(config, "gdpo_length_limit", _cfg_get(config, "length_limit", 4000)))
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("gdpo_length_limit must be finite and positive")
    raw_length = (lengths <= limit).to(dtype=scores.dtype)
    conditioned = bool(_cfg_get(config, "condition_length_on_correctness", True))
    length = raw_length * correctness if conditioned else raw_length
    channels = torch.stack([correctness, length], dim=1)
    _set_batch_tensor(data, "gdpo_correctness_reward", correctness)
    _set_batch_tensor(data, "gdpo_length_reward", length)
    _set_batch_tensor(data, "gdpo_raw_length_reward", raw_length)
    _set_batch_tensor(data, "gdpo_response_length", lengths)
    _set_batch_tensor(data, "composer_multi_rewards", channels)
    return channels


def _apply_multi_reward_transform(data: Any, config: Any) -> None:
    multi_rewards = _maybe_get(data, "composer_multi_rewards")
    if multi_rewards is None:
        multi_rewards = _maybe_get(data, "multi_rewards")

    response_mask = data.batch["response_mask"]

    if multi_rewards is None:
        source = str(_cfg_get(config, "multi_reward_source", "")).strip().lower()
        if source in {"math_correctness_length", "gdpo_math"}:
            multi_rewards = _build_gdpo_channels(data, config)
        else:
            raise ValueError(
                "composer.reward_pipeline includes 'multi_reward', but no composer_multi_rewards/multi_rewards "
                "were found. Provide real reward channels or set a real composer.multi_reward_source such as gdpo_math."
            )

    if isinstance(multi_rewards, np.ndarray):
        multi_rewards = torch.from_numpy(multi_rewards)
    if not isinstance(multi_rewards, torch.Tensor):
        raise ValueError(f"multi_rewards must be tensor/np.ndarray, got {type(multi_rewards)}")

    response_mask = data.batch["response_mask"]
    if multi_rewards.ndim == 3:
        if multi_rewards.shape[:2] != response_mask.shape:
            raise ValueError(
                f"3D multi_rewards must align with response mask shape {response_mask.shape}, got {multi_rewards.shape}"
            )
        multi_seq = (multi_rewards * response_mask.unsqueeze(-1)).sum(dim=1)
    elif multi_rewards.ndim == 2:
        multi_seq = multi_rewards
    else:
        raise ValueError(f"multi_rewards must be 2D or 3D, got {multi_rewards.shape}")

    num_rewards = multi_seq.shape[1]
    weights = _cfg_get(config, "multi_reward_weights", None)
    if weights is None:
        weights = [1.0] * num_rewards
    if len(weights) != num_rewards:
        raise ValueError(f"multi_reward_weights length {len(weights)} must match reward dims {num_rewards}")

    weights_tensor = torch.tensor(weights, device=multi_seq.device, dtype=multi_seq.dtype)
    sequence_rewards = (multi_seq * weights_tensor.view(1, -1)).sum(dim=1)

    _set_batch_tensor(data, "composer_multi_rewards", multi_seq)
    _write_sequence_rewards_as_token_rewards(data, sequence_rewards)


def _build_lead_rewards(data: Any, config: Any) -> torch.Tensor:
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]

    sequence_rewards = _sequence_rewards_from_token(token_level_rewards, response_mask)
    sequence_correctness = _resolve_sequence_correctness(data, sequence_rewards)
    alpha = float(_cfg_get(config, "length_reward_alpha", _cfg_get(config, "length_alpha", 0.05)))
    calculator = LengthDependentRewardCalculator(alpha=alpha)

    lengths = response_mask.sum(dim=-1)
    if (lengths == 0).any():
        raise ValueError("LEAD requires a valid response token for each outcome reward")
    adjusted = torch.zeros_like(sequence_rewards, dtype=torch.float32)

    # GRPO-LEAD Eq. (3): standardize correct response lengths within each prompt group q.
    groups = _get_uid_groups(data, sequence_rewards.shape[0])
    for indices in groups.values():
        adjusted[indices] = calculator.compute_from_lengths(lengths[indices], sequence_correctness[indices])
    return adjusted


def _apply_length_dependent_reward_transform(data: Any, config: Any) -> None:
    adjusted = data.batch.get("lead_rewards")
    if adjusted is None:
        adjusted = _build_lead_rewards(data, config)
    # Store each outcome once. Dividing -1 across tokens and summing it back
    # introduces length-dependent rounding errors before group normalization.
    mask = data.batch["response_mask"].bool()
    positions = torch.arange(mask.size(1), device=mask.device)
    last = (mask * positions).amax(dim=-1, keepdim=True)
    token_rewards = adjusted.new_zeros(mask.shape)
    token_rewards.scatter_(1, last, adjusted.unsqueeze(-1))
    _set_batch_tensor(data, "token_level_rewards", token_rewards)
    _set_batch_tensor(data, "composer_sequence_rewards", adjusted)


def _apply_diversity_adjusted_reward_transform(data: Any, config: Any, *, tokenizer: Any | None = None) -> None:
    from grpo_composer.core.rewards.diversity_adjusted import DiversityAdjustedRewardCalculator

    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]

    sequence_rewards = _sequence_rewards_from_token(token_level_rewards, response_mask)
    raw_sequence_rewards = _resolve_dra_reward_source(data, sequence_rewards, config)
    pooled_embeddings = _resolve_dra_embeddings(data, config, tokenizer).to(
        device=sequence_rewards.device, dtype=torch.float32
    )

    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print(pooled_embeddings.shape)

    epsilon = float(_cfg_get(config, "diversity_epsilon", 1e-6))
    adjusted = torch.zeros_like(sequence_rewards)
    weights = torch.zeros_like(sequence_rewards)
    smi = torch.zeros_like(sequence_rewards)
    groups = _get_uid_groups(data, sequence_rewards.shape[0])

    for indices in groups.values():
        idx = torch.tensor(indices, device=sequence_rewards.device, dtype=torch.long)
        grp_rewards = raw_sequence_rewards[idx].unsqueeze(0)
        grp_embeddings = pooled_embeddings[idx].unsqueeze(0).float()
        
        calculator = DiversityAdjustedRewardCalculator(
            rewards=grp_rewards, 
            embedding=grp_embeddings, 
            epsilon=epsilon
        )
        grp_adjusted, grp_weights, grp_smi = calculator.compute_adjustment()
        grp_adjusted = grp_adjusted.squeeze(0)
        weights[idx] = grp_weights.squeeze(0).to(device=weights.device, dtype=weights.dtype)
        smi[idx] = grp_smi.squeeze(0).to(device=smi.device, dtype=smi.dtype)
        adjusted[idx] = grp_adjusted

    _set_batch_tensor(data, "composer_dra_raw_rewards", raw_sequence_rewards)
    _set_batch_tensor(data, "composer_dra_adjusted_rewards", adjusted)
    _set_batch_tensor(data, "composer_dra_weights", weights)
    _set_batch_tensor(data, "composer_dra_smi", smi)

    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print("🧮 [DEBUG] DRA-GRPO Diversity Penalty Applied:")
        print(f"          Raw Sequence Rewards (Mean): {raw_sequence_rewards.mean().item():.4f}")
        print(f"          Adjusted Sequence Rewards (Mean): {adjusted.mean().item():.4f}")
        print(
            "          Diversity Weights (Mean/Min/Max): "
            f"{weights.mean().item():.4f}/{weights.min().item():.4f}/{weights.max().item():.4f}"
        )

    _write_sequence_rewards_as_token_rewards(data, adjusted)


def _apply_frequency_aware_reward_transform(data: Any, config: Any) -> None:
    from grpo_composer.core.rewards.frequency_aware import FrequencyAwareRewardCalculator

    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    
    sequence_rewards = _sequence_rewards_from_token(token_level_rewards, response_mask)
    sequence_correctness = _resolve_sequence_correctness(data, sequence_rewards)
    
    responses = data.batch["responses"]
    adjusted = torch.zeros_like(sequence_rewards)
    groups = _get_uid_groups(data, sequence_rewards.shape[0])

    for indices in groups.values():
        idx = torch.tensor(indices, device=sequence_rewards.device, dtype=torch.long)
        grp_rewards = sequence_correctness[idx]
        grp_responses = responses[idx]
        grp_masks = response_mask[idx]

        # Convert responses to hashable tuples, cropping out padding
        completions = []
        valid_set = set()
        
        for i in range(len(idx)):
            length = grp_masks[i].sum().item()
            # extract only the active tokens
            seq_tuple = tuple(grp_responses[i, :length].tolist())
            completions.append(seq_tuple)
            
            # If the base reward is > 0, it's a valid answer
            if grp_rewards[i].item() > 0:
                valid_set.add(seq_tuple)

        # If there are no valid answers, just use base rewards (which are likely all negative/zero)
        if len(valid_set) == 0:
            adjusted[idx] = grp_rewards
            continue

        invalid_penalty = float(_cfg_get(config, "diversity_invalid_penalty", -1.0))
        calculator = FrequencyAwareRewardCalculator(
            completions=completions,
            valid_set=valid_set,
            invalid_penalty=invalid_penalty
        )
        
        grp_adjusted = calculator.compute_rewards().to(sequence_rewards.device)
        adjusted[idx] = grp_adjusted

    if os.environ.get("GRPO_COMPOSER_DEBUG") == "1":
        print("🧮 [DEBUG] GAPO Frequency-Aware Penalty Applied:")
        print(f"          Original Sequence Rewards (Mean): {sequence_correctness.mean().item():.4f}")
        print(f"          Adjusted Sequence Rewards (Mean): {adjusted.mean().item():.4f}")

    _write_sequence_rewards_as_token_rewards(data, adjusted)


_REWARD_TRANSFORMS = {
    "unlikeliness": _apply_unlikeliness_reward_transform,
    "rank": _apply_rank_enhanced_reward_transform,
    "rts": _apply_rts_reward_transform,
    "posterior": _apply_posterior_reward_transform,
    "multi_reward": _apply_multi_reward_transform,
    "length_dependent": _apply_length_dependent_reward_transform,
    "diversity_adjusted": _apply_diversity_adjusted_reward_transform,
    "frequency_aware": _apply_frequency_aware_reward_transform,
}
