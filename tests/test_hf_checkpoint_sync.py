from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpo_composer.integrations.verl.hf_checkpoint_sync import (
    HfSyncSettings,
    load_hf_safetensors_into_fsdp_model,
    prepare_hf_resume_before_fit,
    resolve_hf_sync_settings,
    upload_checkpoint_to_hf,
)
from grpo_composer.integrations.verl.trainer import _StepMetricsCsvWriter


class _FakeHfApi:
    def __init__(self, cloud_dir: Path, username: str = "LucyShashank", fail_uploads: bool = False):
        self.cloud_dir = cloud_dir
        self.username = username
        self.fail_uploads = fail_uploads
        self.created_repos: list[tuple[str, bool]] = []

    def whoami(self):
        return {"name": self.username}

    def create_repo(self, repo_id: str, repo_type: str = "model", private: bool = False, exist_ok: bool = True):
        self.created_repos.append((repo_id, private))
        (self.cloud_dir / repo_id.replace("/", "__")).mkdir(parents=True, exist_ok=True)

    def upload_folder(
        self,
        folder_path: str,
        repo_id: str,
        repo_type: str = "model",
        commit_message: str = "",
        delete_patterns=None,
    ):
        if self.fail_uploads:
            raise RuntimeError("Simulated network failure")
        dest = self.cloud_dir / repo_id.replace("/", "__")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(folder_path, dest)

    def list_repo_files(self, repo_id: str, repo_type: str = "model"):
        dest = self.cloud_dir / repo_id.replace("/", "__")
        if not dest.is_dir():
            raise FileNotFoundError(f"Repo {repo_id} not found")
        return [str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()]


def test_resolve_hf_sync_settings_deterministic_slug(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_123")
    fake_api = _FakeHfApi(tmp_path / "cloud")

    cfg = {
        "actor_rollout_ref": {"model": {"path": "Qwen/Qwen2.5-3B-Instruct"}},
        "data": {"preset": "gsm8k"},
        "trainer": {"experiment_name": "paper_base_grpo__qwen2.5-3b-instruct__gsm8k"},
        "composer": {"hf_auto_sync": True, "variant_slug": "paper_base_grpo"},
    }
    s1 = resolve_hf_sync_settings(cfg, api=fake_api)
    assert s1.enabled is True
    assert s1.repo_id == "LucyShashank/grpo-paper_base_grpo-qwen2.5-3b-instruct-gsm8k"

    # Re-running with plain experiment_name without __ suffix resolves to the exact same repo_id
    cfg2 = {
        "actor_rollout_ref": {"model": {"path": "Qwen/Qwen2.5-3B-Instruct"}},
        "data": {"preset": "gsm8k"},
        "trainer": {"experiment_name": "paper_base_grpo"},
        "composer": {"hf_auto_sync": True},
    }
    s2 = resolve_hf_sync_settings(cfg2, api=fake_api)
    assert s2.repo_id == s1.repo_id


def test_upload_resume_and_csv_continuation_lifecycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_456")
    cloud_root = tmp_path / "cloud"
    fake_api = _FakeHfApi(cloud_root)

    # Patch hf_hub_download to read from fake cloud_root
    import huggingface_hub

    def _fake_hf_hub_download(repo_id: str, filename: str, repo_type: str = "model", token: str | None = None):
        src = cloud_root / repo_id.replace("/", "__") / filename
        if not src.is_file():
            raise FileNotFoundError(src)
        return str(src)

    def _fake_snapshot_download(repo_id: str, repo_type: str, local_dir: str, token: str | None = None):
        src = cloud_root / repo_id.replace("/", "__")
        shutil.copytree(src, local_dir, dirs_exist_ok=True)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_hub_download)

    settings = HfSyncSettings(
        enabled=True,
        repo_id="LucyShashank/grpo-paper_base_grpo-qwen2.5-3b-instruct-gsm8k",
        private=False,
        delete_local_after_upload=True,
        force_retrain=False,
        token="hf_test_token_456",
        base_model="Qwen/Qwen2.5-3B-Instruct",
        dataset_preset="gsm8k",
        variant_slug="paper_base_grpo",
    )

    # Simulate container #1 saving at step 60/116 and later crashing at step 77
    ckpt_root_1 = tmp_path / "run1_ckpts"
    csv_1 = ckpt_root_1 / "metrics" / "training_metrics.csv"
    writer_1 = _StepMetricsCsvWriter(str(csv_1))
    writer_1.write(0, {"val-core/gsm8k": 0.10})
    writer_1.write(60, {"critic/score/mean": 0.75, "val-core/gsm8k": 0.76})
    writer_1.close()

    step60_dir = ckpt_root_1 / "global_step_60"
    hf60_dir = step60_dir / "actor" / "huggingface"
    hf60_dir.mkdir(parents=True, exist_ok=True)
    (hf60_dir / "model.safetensors").write_bytes(b"FAKE_SAFETENSORS_STEP_60")
    (hf60_dir / "config.json").write_text('{"architectures": ["Qwen2ForCausalLM"]}', encoding="utf-8")
    torch.save({"batch_idx": 60}, step60_dir / "data.pt")
    torch.save({"rng": 1234}, step60_dir / "actor" / "extra_state_world_size_1_rank_0.pt")
    torch.save({"params": torch.arange(8)}, step60_dir / "actor" / "daro.pt")
    (ckpt_root_1 / "latest_checkpointed_iteration.txt").write_text("60", encoding="utf-8")

    ok = upload_checkpoint_to_hf(
        settings,
        local_global_step_folder=step60_dir,
        csv_path=csv_1,
        global_steps=60,
        total_training_steps=116,
        completed=False,
        latest_metrics={"critic/score/mean": 0.75},
        api=fake_api,
    )
    assert ok is True
    # Local checkpoint shards must be deleted after upload succeeds
    assert not step60_dir.exists()
    assert not (ckpt_root_1 / "latest_checkpointed_iteration.txt").exists()

    # Simulate container #2 starting from empty local disk and auto-resuming from HF Hub!
    ckpt_root_2 = tmp_path / "run2_ckpts"
    csv_2 = ckpt_root_2 / "metrics" / "training_metrics.csv"
    resume_state = prepare_hf_resume_before_fit(
        settings,
        default_local_dir=ckpt_root_2,
        csv_path=csv_2,
        total_training_steps=116,
        api=fake_api,
        snapshot_download_fn=_fake_snapshot_download,
    )
    assert resume_state.found is True
    assert resume_state.completed is False
    assert resume_state.global_steps == 60
    assert (ckpt_root_2 / "latest_checkpointed_iteration.txt").read_text().strip() == "60"
    assert (ckpt_root_2 / "global_step_60" / "data.pt").is_file()
    assert (ckpt_root_2 / "global_step_60" / "actor" / "extra_state_world_size_1_rank_0.pt").is_file()
    daro = torch.load(ckpt_root_2 / "global_step_60" / "actor" / "daro.pt", weights_only=True)
    torch.testing.assert_close(daro["params"], torch.arange(8))
    assert (ckpt_root_2 / "global_step_60" / "actor" / "huggingface" / "model.safetensors").is_file()

    # Verify _StepMetricsCsvWriter preserves steps <= 60 and appends step 61..116 cleanly
    writer_2 = _StepMetricsCsvWriter(str(csv_2), resume_up_to_step=60)
    writer_2.write(61, {"critic/score/mean": 0.77})
    writer_2.write(116, {"critic/score/mean": 0.84, "val-core/gsm8k": 0.83})
    writer_2.close()

    with csv_2.open("r", encoding="utf-8") as fh:
        logged_steps = [int(float(r["step"])) for r in csv.DictReader(fh)]
    assert logged_steps == [0, 60, 60, 61, 116, 116]

    # Upload final step 116 (completed=True) and verify container #3 skips redundant training!
    step116_dir = ckpt_root_2 / "global_step_116"
    hf116_dir = step116_dir / "actor" / "huggingface"
    hf116_dir.mkdir(parents=True, exist_ok=True)
    (hf116_dir / "model.safetensors").write_bytes(b"FAKE_SAFETENSORS_STEP_116")
    assert upload_checkpoint_to_hf(
        settings,
        local_global_step_folder=step116_dir,
        csv_path=csv_2,
        global_steps=116,
        total_training_steps=116,
        completed=True,
        api=fake_api,
    )

    ckpt_root_3 = tmp_path / "run3_ckpts"
    csv_3 = ckpt_root_3 / "metrics" / "training_metrics.csv"
    done_state = prepare_hf_resume_before_fit(
        settings,
        default_local_dir=ckpt_root_3,
        csv_path=csv_3,
        total_training_steps=116,
        api=fake_api,
        snapshot_download_fn=_fake_snapshot_download,
    )
    assert done_state.completed is True
    assert done_state.global_steps == 116
    assert csv_3.is_file()


def test_upload_failure_preserves_local_checkpoint(tmp_path: Path):
    fake_api = _FakeHfApi(tmp_path / "cloud", fail_uploads=True)
    settings = HfSyncSettings(
        enabled=True,
        repo_id="LucyShashank/grpo-fail-test",
        delete_local_after_upload=True,
        token="hf_tok",
    )
    step_dir = tmp_path / "ckpts" / "global_step_20"
    (step_dir / "actor" / "huggingface").mkdir(parents=True)
    (step_dir / "actor" / "huggingface" / "model.safetensors").write_bytes(b"DATA")

    ok = upload_checkpoint_to_hf(
        settings,
        local_global_step_folder=step_dir,
        csv_path=None,
        global_steps=20,
        total_training_steps=100,
        completed=False,
        api=fake_api,
        max_retries=1,
    )
    assert ok is False
    assert step_dir.is_dir(), "Local checkpoint must NOT be deleted when HF upload fails!"


def test_load_hf_safetensors_into_tied_embedding_qwen2_model(tmp_path: Path):
    tiny_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    saved_model = Qwen2ForCausalLM(tiny_cfg).to(torch.bfloat16)
    with torch.no_grad():
        for p in saved_model.parameters():
            p.fill_(0.125)

    hf_dir = tmp_path / "tiny_qwen_hf"
    saved_model.save_pretrained(str(hf_dir), safe_serialization=True)
    assert (hf_dir / "model.safetensors").is_file()

    target_model = Qwen2ForCausalLM(tiny_cfg).to(torch.bfloat16)
    with torch.no_grad():
        for p in target_model.parameters():
            p.zero_()

    load_hf_safetensors_into_fsdp_model(target_model, hf_dir)
    for k, v in target_model.state_dict().items():
        assert torch.allclose(v, torch.full_like(v, 0.125)), f"Parameter {k} was not restored!"
