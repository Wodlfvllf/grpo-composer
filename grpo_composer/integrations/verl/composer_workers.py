"""Composer subclass of veRL's :class:`ActorRolloutRefWorker`.

This module defines :class:`ComposerActorRolloutRefWorker`, which extends the
upstream worker in two ways:

1. After the base ``init_model`` builds the FSDP actor (and optional reference)
   modules, the standard ``DataParallelPPOActor`` instances are replaced with
   :class:`ComposerDataParallelPPOActor` so that custom flow-aware logic
   (loss composition, hidden-state surfacing, info-NCE) is used.
2. ``compute_log_prob`` is overridden so the worker forwards the hidden states
   produced by the actor's ``compute_log_prob`` into the returned ``DataProto``
   under both ``hidden_states`` and ``response_hidden_states`` keys, which the
   composer flows (DRA-GRPO, etc.) require.

Step 7 only *defines* the subclass; it is wired into ``ComposerRayPPOTrainer``
via :class:`ComposerTaskRunner` (see ``entrypoint.py``).
"""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

_VERL_IMPORT_ERROR: Optional[Exception] = None
try:
    from verl import DataProto
    from verl.single_controller.base.decorator import (
        Dispatch,
        make_nd_compute_dataproto_dispatch_fn,
        register,
    )
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.fsdp_utils import fsdp_version, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
    from verl.utils.profiler import DistProfiler, log_gpu_memory_usage
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
except Exception as exc:  # pragma: no cover - exercised when verl is absent
    _VERL_IMPORT_ERROR = exc
    DataProto = None
    Dispatch = None
    make_nd_compute_dataproto_dispatch_fn = None
    register = None
    omega_conf_to_dataclass = None
    fsdp_version = None
    load_fsdp_model_to_gpu = None
    offload_fsdp_model_to_cpu = None
    DistProfiler = None
    log_gpu_memory_usage = None
    ActorRolloutRefWorker = object  # type: ignore[assignment]

from .composer_dp_actor import ComposerDataParallelPPOActor

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ComposerActorRolloutRefWorker(ActorRolloutRefWorker):
    """veRL ``ActorRolloutRefWorker`` that uses ``ComposerDataParallelPPOActor``.

    The class is intentionally thin: it lets the upstream ``init_model`` do all
    of the heavy FSDP / rollout / checkpoint plumbing, then swaps the actor
    policy object to the composer subclass while keeping any standalone
    reference policy on upstream ``DataParallelPPOActor`` (whose 2-tuple
    ``compute_log_prob`` return matches upstream ``compute_ref_log_prob``).
    """

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):  # type: ignore[override]
        super().init_model()

        if self._is_actor:
            actor_cfg = omega_conf_to_dataclass(self.config.actor)
            self.actor = ComposerDataParallelPPOActor(
                config=actor_cfg,
                actor_module=self.actor_module_fsdp,
                actor_optimizer=self.actor_optimizer,
            )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="blue", role="actor_compute_log_prob")
    def compute_log_prob(self, data):  # type: ignore[override]
        """Recompute log-probs and surface hidden states for composer flows."""
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        is_lora = data.meta_info.pop("is_lora", False)
        adapter_ctx = self.actor.actor_module.disable_adapter() if is_lora else nullcontext()

        # Align with veRL defaults for log-prob recompute.
        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature

        with self.ulysses_sharding_manager:
            with adapter_ctx:
                output_tuple = self.actor.compute_log_prob(data=data, calculate_entropy=True)

            if not isinstance(output_tuple, (tuple, list)):
                raise TypeError(
                    "Actor compute_log_prob must return a tuple: "
                    "(log_probs, entropys) or (log_probs, entropys, hidden_states)."
                )

            if len(output_tuple) == 3:
                old_log_probs, entropys, hidden_states = output_tuple
            elif len(output_tuple) == 2:
                raise ValueError(
                    "compute_log_prob returned no hidden states. "
                    "DRA-GRPO requires hidden states."
                )
            else:
                raise ValueError(
                    "Unexpected compute_log_prob output length. "
                    f"Expected 2 or 3 values, got {len(output_tuple)}."
                )

            if hidden_states is None:
                raise ValueError(
                    "compute_log_prob returned hidden_states=None. DRA-GRPO requires hidden states."
                )

            tensors = {
                "old_log_probs": old_log_probs,
                "entropys": entropys,
                "hidden_states": hidden_states,
                "response_hidden_states": hidden_states,
            }

            output = DataProto.from_dict(
                tensors=tensors,
                meta_info={"temperature": self.config.rollout.temperature},
            )

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during compute_log_prob", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)
        if self.rank == 0:
            self.actor.save_daro_state(Path(local_path))

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):  # type: ignore[override]
        """Support resuming FSDP actor directly from merged ``huggingface/`` safetensors."""
        if local_path is None:
            return super().load_checkpoint(
                local_path=None, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
            )

        if self._is_actor:
            self.actor.stage_daro_state(Path(local_path))
        super().load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        # When save_contents=['hf_model', 'extra'] / load_contents=['extra'], FSDPCheckpointManager
        # restores RNG & lr_scheduler above while merged weights live in <local_path>/huggingface/.
        if self._is_actor and not getattr(self.checkpoint_manager, "should_load_model", True):
            from .hf_checkpoint_sync import load_hf_safetensors_into_fsdp_model

            hf_dir = Path(local_path) / "huggingface"
            has_weights = hf_dir.is_dir() and (
                any(hf_dir.glob("*.safetensors")) or any(hf_dir.glob("pytorch_model*.bin"))
            )
            if has_weights:
                if self._is_offload_param:
                    load_fsdp_model_to_gpu(self.actor_module_fsdp)
                trust_rc = bool(getattr(self.config.model, "trust_remote_code", False))
                load_hf_safetensors_into_fsdp_model(
                    self.actor_module_fsdp,
                    hf_dir,
                    trust_remote_code=trust_rc,
                )
                if self._is_offload_param:
                    offload_fsdp_model_to_cpu(self.actor_module_fsdp)


__all__ = ["ComposerActorRolloutRefWorker"]
