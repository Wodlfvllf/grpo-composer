"""Info-GRPO latent-seed injection as a :class:`FlowPlugin`.

Replaces the previous ``InfoGRPORolloutAugmentor.wrap_generate_sequences``
monkey-patch on ``actor_rollout_wg.generate_sequences`` /
``async_rollout_manager.generate_sequences``. The trainer now calls
:meth:`InfoGRPOFlowPlugin.before_generate` directly at every rollout site,
so we no longer rebind methods on live worker handles.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
from verl.utils.model import compute_position_id_with_mask

from ..trainer import FlowPlugin


def _coerce_positive_int(value: Any, default: int, name: str) -> int:
    try:
        parsed = int(value)
    except Exception as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {parsed}")
    return parsed


def _inject_latent_seeds(batch: Any, tokenizer: Any, composer_cfg: dict[str, Any] | None = None) -> Any:
    """Append a tokenized latent seed to the second half of each prompt's rollouts.

    ``batch`` is a veRL ``DataProto`` carrying ``input_ids`` /
    ``attention_mask`` shaped ``(B_total, seq_len)`` where
    ``B_total = B_prompts * rollout_n``. The first ``rollout_n // 2``
    trajectories per prompt are left unchanged; the remaining half receive
    a per-prompt random latent seed appended to the prompt.
    """

    debug = os.environ.get("GRPO_COMPOSER_DEBUG") == "1"
    if debug:
        print(
            "[Info-GRPO] Intercepting generation to inject latent seeds into "
            "augmented prompts..."
        )

    input_ids = batch.batch["input_ids"]
    attention_mask = batch.batch["attention_mask"]

    B_total = input_ids.shape[0]
    G_total = batch.meta_info.get("rollout_n", None)
    if G_total is None:
        return batch
    G_total = _coerce_positive_int(G_total, default=1, name="rollout_n")
    if G_total <= 1:
        return batch
    if G_total % 2 != 0:
        raise ValueError("Info-GRPO requires rollout_n to be even: total original + augmented trajectories")

    G = G_total // 2
    B = B_total // G_total
    if B * G_total != B_total:
        raise ValueError(f"Info-GRPO batch size {B_total} must be divisible by rollout_n={G_total}")

    composer_cfg = composer_cfg or {}
    num_latents = _coerce_positive_int(composer_cfg.get("info_num_latents", 10), default=10, name="info_num_latents")
    seed_template = str(composer_cfg.get("info_seed_template", "\nChoosing random seed {z}..."))

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Info-GRPO Algorithm 1: sample z^(i) ~ Uniform({1, ..., K_z}) independently per augmented rollout.
    # Pre-encode all z in 1..K_z so max_add_len is deterministic across multiple DAPO generation batches
    # (prevents DataProto.concat tensor-width mismatch when one gen batch samples z=10 and another z<=9).
    encoded_seed_table: dict[int, list[int]] = {
        z: tokenizer.encode(seed_template.format(z=z), add_special_tokens=False)
        for z in range(1, num_latents + 1)
    }
    max_add_len = max((len(toks) for toks in encoded_seed_table.values()), default=0)

    aug_seed_tokens: dict[tuple[int, int], list[int]] = {}
    aug_latent_ids: dict[tuple[int, int], int] = {}
    for b in range(B):
        for g in range(G, G_total):
            z = random.randint(1, num_latents)
            aug_latent_ids[(b, g)] = z
            aug_seed_tokens[(b, g)] = encoded_seed_table[z]

    if max_add_len == 0:
        return batch

    seq_len = input_ids.shape[1]
    ext_seq_len = seq_len + max_add_len

    new_input_ids = torch.full(
        (B_total, ext_seq_len), pad_token_id, dtype=input_ids.dtype, device=input_ids.device
    )
    new_attention_mask = torch.zeros(
        (B_total, ext_seq_len), dtype=attention_mask.dtype, device=attention_mask.device
    )

    # Place active tokens at the right edge to keep safe left-padding for generation.
    new_raw_prompt_ids: list[list[int]] = []
    for b in range(B):
        for g in range(G_total):
            idx = b * G_total + g
            row_ids = input_ids[idx]
            row_mask = attention_mask[idx]
            active_ids = row_ids[row_mask == 1]

            if g < G:
                final_ids = active_ids
            else:
                seed_tokens = aug_seed_tokens[(b, g)]
                seed_tensor = torch.tensor(
                    seed_tokens, dtype=row_ids.dtype, device=row_ids.device
                )
                final_ids = torch.cat([active_ids, seed_tensor])

            new_raw_prompt_ids.append(final_ids.detach().cpu().tolist())
            L = len(final_ids)
            new_input_ids[idx, -L:] = final_ids
            new_attention_mask[idx, -L:] = 1

    batch.batch["input_ids"] = new_input_ids
    batch.batch["attention_mask"] = new_attention_mask
    if "position_ids" in batch.batch:
        position_ids = batch.batch["position_ids"]
        new_position_ids = compute_position_id_with_mask(new_attention_mask).to(
            device=position_ids.device,
            dtype=position_ids.dtype,
        )
        if position_ids.dim() == 3:
            new_position_ids = new_position_ids.unsqueeze(1).expand(-1, position_ids.shape[1], -1)
        batch.batch["position_ids"] = new_position_ids

    info_is_augmented: list[bool] = []
    info_latent_id: list[int] = []
    for b in range(B):
        for g in range(G_total):
            is_augmented = g >= G
            info_is_augmented.append(is_augmented)
            info_latent_id.append(aug_latent_ids[(b, g)] if is_augmented else -1)

    non_tensor_batch = getattr(batch, "non_tensor_batch", None)
    if non_tensor_batch is not None:
        if "raw_prompt_ids" in non_tensor_batch:
            non_tensor_batch["raw_prompt_ids"] = np.empty(len(new_raw_prompt_ids), dtype=object)
            non_tensor_batch["raw_prompt_ids"][:] = new_raw_prompt_ids
        non_tensor_batch["info_is_augmented"] = np.asarray(info_is_augmented, dtype=bool)
        non_tensor_batch["info_latent_id"] = np.asarray(info_latent_id, dtype=np.int64)

    batch.meta_info["info_num_latents"] = num_latents
    return batch


class InfoGRPOFlowPlugin(FlowPlugin):
    """Inject Info-GRPO latent seeds before each rollout call."""

    def configure(self, trainer) -> None:
        self._tokenizer = trainer.tokenizer
        self._composer_cfg = getattr(trainer, "composer_config_dict", {}) or {}

    def before_generate(self, trainer, batch):
        return _inject_latent_seeds(batch, self._tokenizer, self._composer_cfg)
