"""Automatic Hugging Face Hub checkpoint sync & mid-epoch resume for GRPO-Composer.

Designed for ephemeral GPU environments (Molab, Colab, spot instances):
- On every ``save_freq`` step (and ``is_last_step``), uploads merged ``bf16``
  Hugging Face ``safetensors`` + tokenizer to the root of a deterministic HF
  model repo (so the repo is immediately usable with ``from_pretrained`` / vLLM),
  alongside ``training_metrics.csv`` and lightweight ``_composer_resume/``
  metadata (``data.pt`` dataloader state, ``extra_state`` RNG/LR scheduler,
  and ``daro.pt`` difficulty weights and auxiliary AdamW state when applicable),
  then deletes local checkpoint shards so container disk never fills up.
- On startup, queries the deterministic HF repo for ``_composer_resume/resume_meta.json``:
  * If ``completed=True`` (or ``global_steps >= total_training_steps``), restores
    ``training_metrics.csv`` locally and skips redundant training.
  * If ``0 < global_steps < total_training_steps``, downloads the HF snapshot into
    ``<default_local_dir>/global_step_<N>/`` so ``ComposerRayPPOTrainer._load_checkpoint``
    resumes seamlessly at ``global_steps + 1`` while keeping ``Role.RefPolicy`` on
    the original untouched base model.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

logger = logging.getLogger(__name__)

_RESUME_SUBDIR = "_composer_resume"
_RESUME_META_FILE = f"{_RESUME_SUBDIR}/resume_meta.json"
_WHOAMI_CACHE: dict[str, str] = {}


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        val = obj.get(key, default)
        return default if val is None else val
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            val = getter(key, default)
            return default if val is None else val
        except Exception:
            pass
    try:
        val = getattr(obj, key)
        return default if val is None else val
    except Exception:
        return default


def _cfg_get_nested(obj: Any, path: tuple[str, ...], default: Any = None) -> Any:
    cur = obj
    for part in path:
        if cur is None:
            return default
        cur = _cfg_get(cur, part, None)
    return default if cur is None else cur


def _to_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _sanitize_hf_slug(text: str, max_len: int = 86) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(text).strip().lower())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-._")
    if not cleaned:
        cleaned = "grpo-run"
    return cleaned[:max_len].rstrip("-._")


def get_hf_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    try:
        from huggingface_hub import get_token

        tok = get_token()
        if tok:
            return str(tok).strip()
    except Exception:
        pass
    return None


def _resolve_hf_username(token: str, api: Any = None) -> str:
    if token in _WHOAMI_CACHE:
        return _WHOAMI_CACHE[token]
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    info = api.whoami()
    username = str(info.get("name") or "").strip()
    if not username:
        raise RuntimeError("Could not resolve Hugging Face username from HF_TOKEN via whoami().")
    _WHOAMI_CACHE[token] = username
    return username


@dataclass
class HfSyncSettings:
    enabled: bool
    repo_id: str | None = None
    private: bool = False
    delete_local_after_upload: bool = True
    force_retrain: bool = False
    token: str | None = None
    base_model: str = ""
    dataset_preset: str = ""
    variant_slug: str = ""


def resolve_hf_sync_settings(
    config: Any,
    composer_cfg: Mapping[str, Any] | None = None,
    *,
    api: Any = None,
) -> HfSyncSettings:
    """Resolve deterministic HF Hub sync settings from config + environment."""
    if composer_cfg is None:
        raw_comp = _cfg_get(config, "composer", None)
        if raw_comp is not None and not isinstance(raw_comp, Mapping):
            try:
                from omegaconf import OmegaConf

                composer_cfg = OmegaConf.to_container(raw_comp, resolve=True)  # type: ignore[assignment]
            except Exception:
                composer_cfg = {}
        else:
            composer_cfg = raw_comp or {}

    explicit_repo = str(_cfg_get(composer_cfg, "hf_checkpoint_repo", "") or "").strip()
    env_flag = os.environ.get("GRPO_COMPOSER_HF_AUTO_SYNC")
    enabled = _to_bool(
        _cfg_get(composer_cfg, "hf_auto_sync", env_flag),
        default=bool(explicit_repo),
    )
    if not enabled:
        return HfSyncSettings(enabled=False)

    token = get_hf_token()
    if not token:
        print(
            "[grpo_composer][hf-sync] WARNING: hf_auto_sync=True, but no HF_TOKEN found. "
            "Disabling Hugging Face checkpoint sync for this run."
        )
        return HfSyncSettings(enabled=False)

    private = _to_bool(_cfg_get(composer_cfg, "hf_private", False), default=False)
    delete_local = _to_bool(_cfg_get(composer_cfg, "hf_delete_local_after_upload", True), default=True)
    force_retrain = _to_bool(_cfg_get(composer_cfg, "hf_force_retrain", False), default=False)

    base_model = str(_cfg_get_nested(config, ("actor_rollout_ref", "model", "path"), "model") or "model")
    dataset_preset = str(_cfg_get_nested(config, ("data", "preset"), "custom") or "custom")
    variant_slug = str(
        _cfg_get(composer_cfg, "variant_slug", None)
        or _cfg_get_nested(config, ("trainer", "experiment_name"), "grpo")
        or "grpo"
    )

    if explicit_repo:
        if "/" in explicit_repo:
            owner, name = explicit_repo.split("/", 1)
            repo_id = f"{owner.strip()}/{_sanitize_hf_slug(name, max_len=92)}"
        else:
            owner = str(_cfg_get(composer_cfg, "hf_repo_owner", "") or "").strip() or _resolve_hf_username(
                token, api=api
            )
            repo_id = f"{owner}/{_sanitize_hf_slug(explicit_repo, max_len=92)}"
    else:
        owner = str(_cfg_get(composer_cfg, "hf_repo_owner", "") or "").strip() or _resolve_hf_username(
            token, api=api
        )
        prefix = str(_cfg_get(composer_cfg, "hf_repo_prefix", "grpo") or "grpo").strip()
        model_short = Path(base_model.rstrip("/")).name
        # Avoid repeating model/dataset if experiment_name already embeds them
        clean_variant = variant_slug.split("__")[0]
        raw_name = f"{prefix}-{clean_variant}-{model_short}-{dataset_preset}"
        repo_id = f"{owner}/{_sanitize_hf_slug(raw_name, max_len=92)}"

    return HfSyncSettings(
        enabled=True,
        repo_id=repo_id,
        private=private,
        delete_local_after_upload=delete_local,
        force_retrain=force_retrain,
        token=token,
        base_model=base_model,
        dataset_preset=dataset_preset,
        variant_slug=variant_slug,
    )


def _build_model_card(
    settings: HfSyncSettings,
    *,
    global_steps: int,
    total_training_steps: int,
    completed: bool,
    latest_metrics: Mapping[str, Any] | None = None,
) -> str:
    status_badge = "Completed" if completed else f"In Progress ({global_steps}/{total_training_steps})"
    metric_lines = []
    if latest_metrics:
        for key in sorted(latest_metrics.keys()):
            if key.startswith("val") or key in {
                "critic/score/mean",
                "actor/pg_loss",
                "actor/kl_loss",
                "actor/reg_term",
                "actor/entropy",
                "response_length/mean",
            }:
                try:
                    metric_lines.append(f"| `{key}` | `{float(latest_metrics[key]):.6g}` |")
                except Exception:
                    pass
    metrics_table = (
        "\n".join(["| Metric | Latest Value |", "| :--- | :--- |", *metric_lines])
        if metric_lines
        else "*Metrics stored in `training_metrics.csv`.*"
    )
    return f"""---
base_model: {settings.base_model}
library_name: transformers
tags:
  - grpo-composer
  - verl
  - rlvr
  - {settings.dataset_preset}
---

# {settings.repo_id}

Automatically synced checkpoint from **GRPO-Composer**.

- **Variant:** `{settings.variant_slug}`
- **Base Model:** `{settings.base_model}`
- **Dataset Preset:** `{settings.dataset_preset}`
- **Training Progress:** `{global_steps} / {total_training_steps}` (**{status_badge}**)

## Latest Metrics Snapshot

{metrics_table}

## Artifacts Included
- Root `model*.safetensors`, `config.json`, `tokenizer.json`: Merged `bfloat16` Hugging Face checkpoint (loadable directly via `AutoModelForCausalLM.from_pretrained("{settings.repo_id}")` or `vLLM`).
- `training_metrics.csv`: Full step-by-step training & validation metrics log.
- `_composer_resume/`: Dataloader (`data.pt`) & RNG/scheduler state (`extra_state*.pt`) for automatic mid-epoch resumption.
"""


def upload_checkpoint_to_hf(
    settings: HfSyncSettings,
    *,
    local_global_step_folder: str | Path,
    csv_path: str | Path | None,
    global_steps: int,
    total_training_steps: int,
    completed: bool,
    latest_metrics: Mapping[str, Any] | None = None,
    api: Any = None,
    max_retries: int = 3,
) -> bool:
    """Upload merged HF safetensors + resume state + CSV to Hugging Face Hub."""
    if not settings.enabled or not settings.repo_id or not settings.token:
        return False

    step_dir = Path(local_global_step_folder)
    actor_dir = step_dir / "actor"
    hf_dir = actor_dir / "huggingface"
    if not hf_dir.is_dir():
        print(f"[grpo_composer][hf-sync] WARNING: {hf_dir} missing; skipping HF upload at step {global_steps}.")
        return False

    # Verify safetensors or bin weights exist; if FSDP saved raw shard without hf_model, merge on CPU first.
    has_hf_weights = any(hf_dir.glob("*.safetensors")) or any(hf_dir.glob("pytorch_model*.bin"))
    if not has_hf_weights and any(actor_dir.glob("model_world_size_*_rank_0.pt")):
        try:
            from verl.model_merger.base_model_merger import ModelMergerConfig
            from verl.model_merger.fsdp_model_merger import FSDPModelMerger

            print(f"[grpo_composer][hf-sync] Merging FSDP shards on CPU into {hf_dir} ...")
            merger_cfg = ModelMergerConfig(
                operation="merge",
                backend="fsdp",
                local_dir=str(actor_dir),
                target_dir=str(hf_dir),
                hf_model_config_path=str(hf_dir),
            )
            merger = FSDPModelMerger(merger_cfg)
            merger.merge_and_save()
            merger.cleanup()
        except Exception as exc:
            print(f"[grpo_composer][hf-sync] ERROR merging FSDP checkpoint at step {global_steps}: {exc}")
            return False

    # Stage lightweight _composer_resume/ + training_metrics.csv + README.md inside hf_dir for a single atomic commit
    resume_dir = hf_dir / _RESUME_SUBDIR
    resume_dir.mkdir(parents=True, exist_ok=True)

    meta_payload = {
        "global_steps": int(global_steps),
        "total_training_steps": int(total_training_steps),
        "completed": bool(completed),
        "base_model": settings.base_model,
        "dataset_preset": settings.dataset_preset,
        "variant": settings.variant_slug,
        "updated_at": time.time(),
    }
    (resume_dir / "resume_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    data_pt = step_dir / "data.pt"
    if data_pt.is_file():
        shutil.copy2(data_pt, resume_dir / "data.pt")

    for extra_pt in actor_dir.glob("extra_state_world_size_*_rank_*.pt"):
        shutil.copy2(extra_pt, resume_dir / extra_pt.name)
    if (actor_dir / "daro.pt").is_file():
        shutil.copy2(actor_dir / "daro.pt", resume_dir / "daro.pt")

    fsdp_cfg_json = actor_dir / "fsdp_config.json"
    if fsdp_cfg_json.is_file():
        shutil.copy2(fsdp_cfg_json, resume_dir / "fsdp_config.json")

    if csv_path is not None and Path(csv_path).is_file():
        shutil.copy2(csv_path, hf_dir / "training_metrics.csv")

    (hf_dir / "README.md").write_text(
        _build_model_card(
            settings,
            global_steps=global_steps,
            total_training_steps=total_training_steps,
            completed=completed,
            latest_metrics=latest_metrics,
        ),
        encoding="utf-8",
    )

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=settings.token)

    commit_msg = (
        f"Final checkpoint step {global_steps}/{total_training_steps} (completed)"
        if completed
        else f"Auto-sync checkpoint step {global_steps}/{total_training_steps}"
    )

    t0 = time.time()
    uploaded_ok = False
    for attempt in range(1, max_retries + 1):
        try:
            api.create_repo(repo_id=settings.repo_id, repo_type="model", private=settings.private, exist_ok=True)
            api.upload_folder(
                folder_path=str(hf_dir),
                repo_id=settings.repo_id,
                repo_type="model",
                commit_message=commit_msg,
                delete_patterns=["*.safetensors", "pytorch_model*.bin", f"{_RESUME_SUBDIR}/*"],
            )
            uploaded_ok = True
            break
        except Exception as exc:
            print(
                f"[grpo_composer][hf-sync] Upload attempt {attempt}/{max_retries} failed for "
                f"{settings.repo_id} (step {global_steps}): {exc}"
            )
            if attempt < max_retries:
                time.sleep(2.0 * attempt)

    if not uploaded_ok:
        print(
            f"[grpo_composer][hf-sync] WARNING: Keeping local checkpoint {step_dir} on disk "
            "because Hugging Face upload did not succeed."
        )
        return False

    elapsed = time.time() - t0
    print(
        f"[grpo_composer][hf-sync] ☁️ Uploaded step {global_steps}/{total_training_steps} "
        f"to https://huggingface.co/{settings.repo_id} in {elapsed:.1f}s"
    )

    if settings.delete_local_after_upload:
        try:
            shutil.rmtree(step_dir, ignore_errors=True)
            latest_txt = step_dir.parent / "latest_checkpointed_iteration.txt"
            if latest_txt.is_file():
                latest_txt.unlink()
            print(f"[grpo_composer][hf-sync] 🧹 Removed synced local checkpoint {step_dir} to keep disk free.")
        except Exception as exc:
            print(f"[grpo_composer][hf-sync] Note: could not remove {step_dir}: {exc}")

    return True


@dataclass
class HfResumeState:
    found: bool = False
    completed: bool = False
    global_steps: int = 0
    repo_id: str | None = None
    staged_step_dir: Path | None = None


def prepare_hf_resume_before_fit(
    settings: HfSyncSettings,
    *,
    default_local_dir: str | Path,
    csv_path: str | Path,
    total_training_steps: int,
    api: Any = None,
    snapshot_download_fn: Any = None,
) -> HfResumeState:
    """Check Hugging Face Hub for a saved run and stage local files for ``_load_checkpoint``."""
    if not settings.enabled or not settings.repo_id or not settings.token:
        return HfResumeState(found=False)

    if settings.force_retrain:
        print(
            f"[grpo_composer][hf-sync] hf_force_retrain=True -> ignoring any prior checkpoint in {settings.repo_id}."
        )
        return HfResumeState(found=False, repo_id=settings.repo_id)

    local_root = Path(default_local_dir)
    # If a valid local checkpoint already exists on disk, let local resume take precedence
    local_latest = local_root / "latest_checkpointed_iteration.txt"
    if local_latest.is_file():
        try:
            local_step = int(local_latest.read_text(encoding="utf-8").strip())
            if (local_root / f"global_step_{local_step}").is_dir():
                print(
                    f"[grpo_composer][hf-sync] Local checkpoint global_step_{local_step} already present in {local_root}."
                )
                return HfResumeState(
                    found=True,
                    completed=bool(total_training_steps > 0 and local_step >= total_training_steps),
                    global_steps=local_step,
                    repo_id=settings.repo_id,
                    staged_step_dir=local_root / f"global_step_{local_step}",
                )
        except Exception:
            pass

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=settings.token)

    try:
        repo_files = set(api.list_repo_files(repo_id=settings.repo_id, repo_type="model"))
    except Exception:
        print(
            f"[grpo_composer][hf-sync] No existing repo https://huggingface.co/{settings.repo_id} — starting fresh from step 0."
        )
        return HfResumeState(found=False, repo_id=settings.repo_id)

    if _RESUME_META_FILE not in repo_files:
        print(
            f"[grpo_composer][hf-sync] Repo {settings.repo_id} has no {_RESUME_META_FILE} — starting fresh from step 0."
        )
        return HfResumeState(found=False, repo_id=settings.repo_id)

    from huggingface_hub import hf_hub_download

    meta_local = hf_hub_download(
        repo_id=settings.repo_id,
        filename=_RESUME_META_FILE,
        repo_type="model",
        token=settings.token,
    )
    meta = json.loads(Path(meta_local).read_text(encoding="utf-8"))
    resumed_step = int(meta.get("global_steps", 0) or 0)
    is_completed = bool(meta.get("completed", False)) or (
        total_training_steps > 0 and resumed_step >= total_training_steps
    )

    # Restore training_metrics.csv first so leaderboard/plots and CSV appending have full history
    if "training_metrics.csv" in repo_files:
        try:
            dl_csv = hf_hub_download(
                repo_id=settings.repo_id,
                filename="training_metrics.csv",
                repo_type="model",
                token=settings.token,
            )
            csv_dest = Path(csv_path)
            csv_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dl_csv, csv_dest)
            print(f"[grpo_composer][hf-sync] 📥 Restored training_metrics.csv (up to step {resumed_step}) from {settings.repo_id}.")
        except Exception as exc:
            print(f"[grpo_composer][hf-sync] Warning: failed to restore training_metrics.csv: {exc}")

    if is_completed or resumed_step <= 0:
        if is_completed:
            print(
                f"[grpo_composer][hf-sync] ✅ Run already completed at step {resumed_step}/{total_training_steps} "
                f"on https://huggingface.co/{settings.repo_id}!"
            )
        return HfResumeState(
            found=is_completed,
            completed=is_completed,
            global_steps=resumed_step,
            repo_id=settings.repo_id,
        )

    # Download model snapshot + _composer_resume artifacts to stage global_step_<resumed_step>
    print(
        f"[grpo_composer][hf-sync] 🔄 Found intermediate checkpoint at step {resumed_step}/{total_training_steps} "
        f"in https://huggingface.co/{settings.repo_id} — downloading for seamless resume..."
    )
    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download as snapshot_download_fn

    step_dir = local_root / f"global_step_{resumed_step}"
    actor_dir = step_dir / "actor"
    hf_dir = actor_dir / "huggingface"
    hf_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download_fn(
        repo_id=settings.repo_id,
        repo_type="model",
        local_dir=str(hf_dir),
        token=settings.token,
    )

    resume_src = hf_dir / _RESUME_SUBDIR
    if (resume_src / "data.pt").is_file():
        shutil.copy2(resume_src / "data.pt", step_dir / "data.pt")
    for extra_pt in resume_src.glob("extra_state_world_size_*_rank_*.pt"):
        shutil.copy2(extra_pt, actor_dir / extra_pt.name)
    if (resume_src / "daro.pt").is_file():
        shutil.copy2(resume_src / "daro.pt", actor_dir / "daro.pt")
    if (resume_src / "fsdp_config.json").is_file():
        shutil.copy2(resume_src / "fsdp_config.json", actor_dir / "fsdp_config.json")

    (local_root / "latest_checkpointed_iteration.txt").write_text(str(resumed_step), encoding="utf-8")
    print(f"[grpo_composer][hf-sync] ✅ Staged resume checkpoint at {step_dir} (will continue from step {resumed_step + 1}).")

    return HfResumeState(
        found=True,
        completed=False,
        global_steps=resumed_step,
        repo_id=settings.repo_id,
        staged_step_dir=step_dir,
    )


def load_hf_safetensors_into_fsdp_model(
    actor_module_fsdp: torch.nn.Module,
    hf_dir: str | Path,
    *,
    trust_remote_code: bool = False,
) -> None:
    """Load merged Hugging Face ``safetensors`` weights from ``hf_dir`` into ``actor_module_fsdp``."""
    hf_path = Path(hf_dir)
    if not hf_path.is_dir():
        raise FileNotFoundError(f"Expected Hugging Face checkpoint directory at {hf_path}")

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForTokenClassification

    model_cfg = AutoConfig.from_pretrained(str(hf_path), trust_remote_code=trust_remote_code)
    arch = (getattr(model_cfg, "architectures", None) or ["AutoModelForCausalLM"])[0]
    if "ForTokenClassification" in arch:
        auto_cls = AutoModelForTokenClassification
    else:
        auto_cls = AutoModelForCausalLM

    print(f"[grpo_composer][hf-sync] Loading merged HF weights from {hf_path} into FSDP actor...")
    cpu_model = auto_cls.from_pretrained(
        str(hf_path),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    full_state = cpu_model.state_dict()

    try:
        from verl.utils.fsdp_utils import fsdp2_load_full_state_dict, fsdp_version, get_fsdp_state_ctx

        ver = fsdp_version(actor_module_fsdp)
    except Exception:
        ver = 0

    if ver == 1:
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType

        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with get_fsdp_state_ctx(
            actor_module_fsdp,
            state_type=StateDictType.FULL_STATE_DICT,
            state_cfg=cfg,
            optim_cfg=None,
        ):
            actor_module_fsdp.load_state_dict(full_state, strict=True)
    elif ver == 2:
        was_cpu_offloaded = any(p.device.type == "cpu" for p in actor_module_fsdp.parameters())
        fsdp2_load_full_state_dict(
            actor_module_fsdp,
            full_state,
            cpu_offload=True if was_cpu_offloaded else None,
        )
    else:
        actor_module_fsdp.load_state_dict(full_state, strict=True)

    del full_state
    del cpu_model
    gc.collect()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    print("[grpo_composer][hf-sync] ✅ Restored FSDP actor weights from merged HF checkpoint.")
