"""Executable end-to-end math & wiring verification across ALL runnable papers and all 26 hybrids.

Validates every variant in Track I (published papers) and Track II (26 Molab hybrids)
through config parsing, RefPolicy auto-registration, reward transforms, advantage
estimation, policy-loss forward + backward passes, and auxiliary optimizer gradients.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from omegaconf import OmegaConf

import grpo_composer.integrations.verl  # noqa: F401
from grpo_composer.core.aggregation.difficulty_weighted import DifficultyWeightedAggregation
from grpo_composer.core.aggregation.group_learnable import GroupLearnableAggregation
from grpo_composer.core.aggregation.token_sum import TokenSumAggregation
from grpo_composer.core.rewards.diversity_adjusted import DiversityAdjustedRewardCalculator
from grpo_composer.integrations.verl.entrypoint import composer_needs_reference_policy
from grpo_composer.integrations.verl.flow_plugins.info_grpo import _inject_latent_seeds
from grpo_composer.integrations.verl.loss_context import (
    clear_composer_batch_context,
    set_composer_batch_context,
    set_composer_config,
)
from grpo_composer.integrations.verl.losses import compute_composer_loss
from grpo_composer.integrations.verl.trainer import (
    _lead_filter_values,
    _lead_metrics,
    _parse_reward_pipeline,
    _reward_pipeline_requires_hidden_states,
    _varying_prompt_uids,
    composer_compute_advantage,
)
from grpo_composer.integrations.verl.utils import _compute_tr_token_weights
from grpo_composer.rewards import amir_xml, dra_math, gdpo_math, posterior
from scripts.launcher_common import build_training_overrides, composer_yaml_to_overrides

REPO_ROOT = Path(__file__).resolve().parents[1]

RUNNABLE_PAPER_YAMLS = [
    REPO_ROOT / "configs" / "base_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "dr_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "dapo.yaml",
    REPO_ROOT / "configs" / "papers" / "tr_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "krpo.yaml",
    REPO_ROOT / "configs" / "papers" / "ms_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "lambda_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "daro.yaml",
    REPO_ROOT / "configs" / "papers" / "tic_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "grpo_lead.yaml",
    REPO_ROOT / "configs" / "papers" / "rewarding_unlikely.yaml",
    REPO_ROOT / "configs" / "papers" / "info_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "dra_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "dra_dr_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "amir_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "gdpo.yaml",
    REPO_ROOT / "configs" / "papers" / "posterior_grpo.yaml",
    REPO_ROOT / "configs" / "papers" / "xrpo.yaml",
]


class _MockBatch:
    def __init__(self, batch: dict[str, torch.Tensor], non_tensor_batch: dict[str, Any], meta_info: dict[str, Any]):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch
        self.meta_info = meta_info


def _make_synthetic_batch(num_prompts: int = 2, rollout_n: int = 8, resp_len: int = 12, hidden_dim: int = 16):
    torch.manual_seed(42)
    B = num_prompts * rollout_n
    T = resp_len

    mask = torch.zeros((B, T), dtype=torch.float32)
    lengths = []
    for i in range(B):
        L = 4 + (i % (T - 3))
        mask[i, :L] = 1.0
        lengths.append(L)

    # Mixed binary rewards per prompt (both 0 and 1 present, non-degenerate)
    seq_r = torch.tensor(
        [1.0 if (g % 2 == 0) else 0.0 for _ in range(num_prompts) for g in range(rollout_n)],
        dtype=torch.float32,
    )
    token_rewards = torch.zeros((B, T), dtype=torch.float32)
    for i, L in enumerate(lengths):
        token_rewards[i, L - 1] = seq_r[i]

    # Diverse log_probs spanning high-prob (-0.05 -> p=0.95) and low-prob (-2.5 -> p=0.08)
    old_lp = (-0.05 - 2.4 * torch.rand((B, T))) * mask
    ref_lp = old_lp - 0.05 * torch.randn((B, T)) * mask
    # Live log_prob shifted slightly from old_lp so ratios != 1 and clip bounds are exercised
    live_lp = (old_lp + 0.08 * torch.randn((B, T)) * mask).detach().requires_grad_(True)
    # Full-vocab categorical token Shannon entropies (positive, differentiable)
    raw_logits = torch.randn((B, T, 32), requires_grad=True)
    probs = torch.softmax(raw_logits, dim=-1)
    entropy = -(probs * torch.log_softmax(raw_logits, dim=-1)).sum(dim=-1)

    # Hidden states including opposing directions (negative cosines!) to stress-test DRA SMI
    hidden = torch.randn((B, T, hidden_dim))
    uid = np.array([f"prompt_{p}" for p in range(num_prompts) for _ in range(rollout_n)], dtype=object)

    batch = _MockBatch(
        batch={
            "token_level_rewards": token_rewards.clone(),
            "token_level_scores": token_rewards.clone(),
            "response_mask": mask,
            "old_log_probs": old_lp,
            "ref_log_prob": ref_lp,
            "hidden_states": hidden,
            "response_hidden_states": hidden,
            "composer_format_rewards": torch.ones(B),
            "composer_outcome_rewards": seq_r.clone(),
            "composer_thinking_rewards": 0.5 * seq_r.clone(),
        },
        non_tensor_batch={"uid": uid},
        meta_info={"rollout_n": rollout_n},
    )
    return batch, live_lp, entropy, raw_logits


def _run_variant_forward_backward(slug: str, raw_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(raw_cfg)
    comp = dict(cfg.get("composer", {}) or {})
    algo = dict(cfg.get("algorithm", {}) or {})

    # For unit testing DRA offline without downloading Jina weights, swap sentence_encoder -> actor_hidden
    if comp.get("diversity_embedding_source") == "sentence_encoder":
        comp["diversity_embedding_source"] = "actor_hidden"

    rollout_n = 8
    batch, live_lp, entropy, raw_logits = _make_synthetic_batch(num_prompts=2, rollout_n=rollout_n, resp_len=12)

    adv_cfg = {**comp, **algo}
    adv_estimator = str(algo.get("adv_estimator", "grpo"))
    norm_adv_by_std = bool(algo.get("norm_adv_by_std_in_grpo", True))

    set_composer_config(comp)
    clear_composer_batch_context()

    # 1) Check hidden-states requirement detection on top-level config
    top_omega = OmegaConf.create(
        {
            "algorithm": algo,
            "actor_rollout_ref": {
                "actor": {"policy_loss": {"loss_mode": "composer"}},
                "rollout": {"n": rollout_n},
            },
            "composer": comp,
        }
    )
    if "diversity_adjusted" in _parse_reward_pipeline(top_omega):
        assert _reward_pipeline_requires_hidden_states(top_omega) is True

    # 2) Check RefPolicy auto-registration contract
    reg_name = str(comp.get("regularizer", "none")).lower()
    reg_coef = float(comp.get("reg_coef", 0.0) or 0.0)
    expected_ref = reg_name in {"kl", "weighted_kl", "preference"} and reg_coef > 0.0
    assert composer_needs_reference_policy(top_omega) is expected_ref, f"[{slug}] RefPolicy mismatch"

    # 3) Run reward pipeline + advantage estimation
    batch = composer_compute_advantage(
        batch,
        adv_estimator=adv_estimator,
        num_repeat=rollout_n,
        norm_adv_by_std_in_grpo=norm_adv_by_std,
        config=adv_cfg,
    )
    advantages = batch.batch["advantages"]
    assert torch.isfinite(advantages).all(), f"[{slug}] Non-finite advantages"
    # Padding positions must have exact zero advantage
    pad_mask = batch.batch["response_mask"] == 0
    assert torch.all(advantages[pad_mask] == 0.0), f"[{slug}] Non-zero padding advantage"
    assert advantages.abs().sum().item() > 0.0, f"[{slug}] All-zero advantages"

    # 4) Build actor config mimicking veRL FSDPActorConfig defaults (including clip_ratio_high=0.2 trap!)
    actor_cfg = SimpleNamespace(
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        clip_ratio_c=3.0,
        loss_agg_mode="token-mean",
    )

    agg_mode = str(comp.get("agg_mode", "token_mean")).lower()
    extra_kwargs: dict[str, Any] = {
        "composer_config": comp,
        "ref_log_prob": batch.batch["ref_log_prob"],
        "token_level_rewards": batch.batch["token_level_rewards"],
        "sequence_rewards": (batch.batch["token_level_rewards"] * batch.batch["response_mask"]).sum(dim=-1),
        "uid": batch.non_tensor_batch["uid"],
        "rollout_n": rollout_n,
        "entropy": entropy,
    }

    aux_params: list[torch.nn.Parameter] = []
    batch_ctx: dict[str, Any] = {"rollout_n": rollout_n}

    if agg_mode == "group_learnable":
        lam_mod = GroupLearnableAggregation(
            lambda_=float(comp.get("lambda_init", 0.0)),
            r=float(comp.get("lambda_r", 0.1111)),
            learnable=bool(comp.get("lambda_learnable", True)),
        )
        batch_ctx["composer_group_learnable_module"] = lam_mod
        if isinstance(lam_mod.lambda_, torch.nn.Parameter):
            aux_params.append(lam_mod.lambda_)

    if agg_mode == "difficulty_weighted":
        num_bins = int(comp.get("difficulty_bins", 8))
        daro_mod = DifficultyWeightedAggregation(
            num_bins=num_bins,
            weight_c=float(comp.get("difficulty_weight_c", 1.0)),
            learnable=True,
            init_weight=1.0,
        )
        batch_ctx["composer_difficulty_agg_module"] = daro_mod
        assert daro_mod.weight_params is not None
        aux_params.append(daro_mod.weight_params)
        B_rows = batch.batch["response_mask"].shape[0]
        mu_bin = num_bins // 2
        extra_kwargs["daro_mu_id_row"] = torch.full((B_rows,), mu_bin, dtype=torch.long)
        total_toks = float(batch.batch["response_mask"].sum().item())
        extra_kwargs["daro_inv_group_tokens_row"] = torch.full((B_rows,), 1.0 / total_toks, dtype=torch.float32)
        extra_kwargs["daro_active_mu_ids"] = torch.tensor([mu_bin], dtype=torch.long)
        extra_kwargs["daro_main_loss_scale"] = 1.0
        extra_kwargs["daro_log_weight_scale"] = 1.0

    set_composer_batch_context(batch_ctx)

    # 5) Forward + Backward through compute_composer_loss
    loss, metrics = compute_composer_loss(
        old_log_prob=batch.batch["old_log_probs"],
        log_prob=live_lp,
        advantages=advantages,
        response_mask=batch.batch["response_mask"],
        loss_agg_mode="token-mean",
        config=actor_cfg,
        **extra_kwargs,
    )

    assert torch.isfinite(loss), f"[{slug}] Non-finite loss: {loss}"
    loss.backward()
    assert live_lp.grad is not None and torch.isfinite(live_lp.grad).all(), f"[{slug}] Non-finite log_prob grad"
    assert live_lp.grad.abs().sum().item() > 0.0, f"[{slug}] Zero log_prob grad"
    # Padding tokens must receive exact zero gradient
    assert torch.all(live_lp.grad[pad_mask] == 0.0), f"[{slug}] Non-zero grad on padded tokens"

    if reg_name == "mutual_info":
        assert raw_logits.grad is not None and raw_logits.grad.abs().sum().item() > 0.0, (
            f"[{slug}] Mutual info regularizer did not backprop through full-vocab categorical entropy!"
        )

    for aux_p in aux_params:
        assert aux_p.grad is not None and torch.isfinite(aux_p.grad).all(), f"[{slug}] Non-finite aux grad"
        assert aux_p.grad.abs().sum().item() > 0.0, f"[{slug}] Zero aux parameter grad!"

    clear_composer_batch_context()
    set_composer_config({})
    return metrics


@pytest.mark.parametrize("yaml_path", RUNNABLE_PAPER_YAMLS, ids=[p.stem for p in RUNNABLE_PAPER_YAMLS])
def test_every_runnable_paper_yaml_e2e(yaml_path: Path, tmp_path: Path) -> None:
    raw_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    # Verify launcher override serialization works cleanly
    overrides = build_training_overrides(
        config_path=yaml_path,
        model="Qwen/Qwen2.5-1.5B-Instruct",
        train_files="/tmp/train.parquet",
        val_files="/tmp/val.parquet",
        run_name=f"test_{yaml_path.stem}",
        total_epochs=1,
        n_gpus_per_node=1,
        checkpoint_dir=tmp_path / yaml_path.stem,
        project_name="test_proj",
        default_logger=["console"],
        extra_overrides="",
    )
    assert any("policy_loss.loss_mode" in ov for ov in overrides)
    _run_variant_forward_backward(yaml_path.stem, raw_cfg)


@pytest.fixture
def make_cpu_actor(monkeypatch):
    from grpo_composer.integrations.verl import composer_dp_actor as actors

    monkeypatch.setattr(actors, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def make_actor(micro, mini=16):
        actor = object.__new__(actors.ComposerDataParallelPPOActor)
        actor.config = SimpleNamespace(
            policy_loss={"loss_mode": "composer"}, use_kl_loss=False, use_dynamic_bsz=False,
            ppo_epochs=1, ppo_mini_batch_size=mini, ppo_micro_batch_size_per_gpu=micro,
        )
        actor.actor_module = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            actor.actor_module.weight.fill_(-2)
        actor.actor_optimizer = torch.optim.SGD(actor.actor_module.parameters(), lr=0.0)
        actor.scaler = None
        actor._forward_micro_batch = lambda inputs, **kw: (
            None, actor.actor_module.weight * inputs["response_mask"], inputs["response_mask"]
        )
        actor._optimizer_step = lambda: actor.actor_module.weight.grad.norm()
        return actor

    yield make_actor
    set_composer_config({})


def test_grpo_lead_all_wrong_has_exact_zero_actor_gradient(make_cpu_actor):
    from verl import DataProto

    cfg = OmegaConf.load(REPO_ROOT / "configs/papers/grpo_lead.yaml")
    mask = (torch.arange(1024) < torch.arange(100, 451, 50)[:, None]).long()
    data = DataProto.from_dict(
        tensors={"token_level_rewards": torch.zeros_like(mask, dtype=torch.float32),
                 "response_mask": mask, "old_log_probs": -2.0 * mask,
                 **{key: torch.zeros_like(mask)
                    for key in ("responses", "input_ids", "attention_mask", "position_ids")}},
        non_tensors={"uid": np.repeat(["wrong"], 8)},
        meta_info={"rollout_n": 8, "temperature": 1.0, "composer_config": dict(cfg.composer)},
    )
    composer_compute_advantage(data, cfg.algorithm.adv_estimator, num_repeat=8, config=cfg.composer)
    assert torch.all(data.batch["token_level_rewards"].sum(-1) == -1)
    assert torch.count_nonzero(data.batch["advantages"]) == 0
    metrics = make_cpu_actor(8, mini=8).update_policy(data)
    assert metrics["actor/pg_loss"] == 0.0
    assert metrics["actor/grad_norm"] == [0.0]


def test_grpo_lead_refill_preserves_length_only_groups_and_raw_scores():
    from verl import DataProto

    cfg = OmegaConf.load(REPO_ROOT / "configs/papers/grpo_lead.yaml")
    lengths = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 3 + [4] * 8)
    mask = torch.arange(8) < lengths[:, None]
    scores = torch.zeros_like(mask, dtype=torch.float32)
    correct = torch.tensor([0] * 8 + [1] * 8 + [1] + [0] * 7 + [1] * 8).bool()
    scores[correct, lengths[correct] - 1] = 1
    data = DataProto.from_dict(
        tensors={"response_mask": mask, "token_level_scores": scores, "token_level_rewards": scores},
        non_tensors={"uid": np.repeat(["wrong", "length", "mixed", "equal"], 8)},
    )
    parts, stats = [], []
    for raw in (data[:16], data[16:]):
        ids = raw.non_tensor_batch["uid"]
        values, diagnostics = _lead_filter_values(raw, cfg.composer, 8)
        stats.append(diagnostics)
        keep = _varying_prompt_uids(ids, values)
        parts.append(raw[np.flatnonzero(np.isin(ids, keep)).tolist()])
    kept = DataProto.concat(parts)
    assert kept.non_tensor_batch["uid"].tolist() == ["length"] * 8 + ["mixed"] * 8
    composer_compute_advantage(kept, cfg.algorithm.adv_estimator, num_repeat=8, config=cfg.composer)
    assert kept.batch["token_level_scores"].sum(-1).tolist() == [1] * 9 + [0] * 7
    shaped = kept.batch["token_level_rewards"]
    assert torch.all(shaped.sum(-1) == kept.batch["lead_rewards"])
    assert torch.all(shaped[~kept.batch["response_mask"]] == 0)
    assert shaped.sum(-1)[8:].tolist() == [1] + [-1] * 7
    advantages = kept.batch["advantages"][:, 0]
    assert advantages[0] > 0 > advantages[7]
    assert advantages[8].item() == pytest.approx(3.70706, abs=1e-5)
    assert advantages[9].item() == pytest.approx(-0.228031, abs=1e-5)
    metrics = _lead_metrics(stats, cfg.composer)
    assert metrics["lead/zero_variance_group_ratio"] == 0.5
    assert metrics["lead/length_only_group_ratio"] == 0.25
    assert metrics["lead/all_wrong_group_ratio"] == 0.25
    assert metrics["lead/pass_rate_mean"] == 17 / 32


def test_daro_actor_partition_and_resume(tmp_path: Path, make_cpu_actor) -> None:
    from verl import DataProto
    from grpo_composer.integrations.verl.entrypoint import _configure_daro_sampling

    cfg = OmegaConf.load(REPO_ROOT / "configs/papers/daro.yaml")
    cfg.data = {"train_batch_size": 64}
    cfg.trainer.update({"total_training_steps": None, "total_epochs": 1})
    _configure_daro_sampling(cfg, 7473)
    assert cfg.data.gen_batch_size == 192 and cfg.trainer.total_training_steps == 116

    # Two 1/8 groups with opposite signed contributions to the same bin.
    lengths = torch.tensor([512] + [16] * 7 + [16] + [128] * 7)
    mask = (torch.arange(512) < lengths[:, None]).float()
    rewards = torch.zeros_like(mask)
    rewards[0, 511] = rewards[8, 15] = 1
    data = DataProto.from_dict(
        tensors={"token_level_rewards": rewards, "response_mask": mask, "old_log_probs": -2 * mask,
                 **{key: torch.zeros_like(mask, dtype=torch.long)
                    for key in ("responses", "input_ids", "attention_mask", "position_ids")}},
        non_tensors={"uid": np.repeat(["a", "b"], 8)},
        meta_info={"rollout_n": 8, "temperature": 1.0, "composer_config": dict(cfg.composer)},
    )
    composer_compute_advantage(data, "grpo", num_repeat=8, config=cfg.composer)
    make_actor = make_cpu_actor
    try:
        missing = make_actor(8)
        missing.stage_daro_state(tmp_path)
        with pytest.raises(RuntimeError, match="Missing or incompatible DARO"):
            missing.update_policy(data)
        split = make_actor(8)
        split_metrics = split.update_policy(data)
        whole_metrics = make_actor(16).update_policy(data)
        for key in ("actor/pg_loss", "actor/grad_norm", "daro/param_grad_1", "daro/loss_1"):
            assert split_metrics[key] == pytest.approx(whole_metrics[key], abs=1e-6)
        assert split_metrics["daro/prompts_1"] == [2]
        assert split_metrics["daro/loss_1"][0] < 0
        assert split_metrics["daro/param_grad_1"][0] < 0
        split.save_daro_state(tmp_path)
        resumed = make_actor(8)
        resumed.stage_daro_state(tmp_path)
        resumed.update_policy(data)
        split.update_policy(data)
        torch.testing.assert_close(resumed._composer_difficulty_agg_module.weight_params,
                                   split._composer_difficulty_agg_module.weight_params)
        torch.testing.assert_close(resumed._composer_difficulty_optimizer.state_dict()["state"],
                                   split._composer_difficulty_optimizer.state_dict()["state"])
    finally:
        set_composer_config({})


def test_all_26_molab_hybrids_e2e(tmp_path: Path) -> None:
    from notebooks.grpo_experiments_molab import app

    outputs, defs = app.run()
    hybrids = defs["HYBRID_VARIANTS"]
    assert len(hybrids) == 26, f"Expected 26 hybrids, got {len(hybrids)}"

    for slug, spec in hybrids.items():
        cfg_file = tmp_path / f"{slug}.yaml"
        cfg_file.write_text(yaml.safe_dump(spec["config"], sort_keys=False), encoding="utf-8")
        ov = composer_yaml_to_overrides(cfg_file)
        assert ov, f"[{slug}] Empty overrides"
        _run_variant_forward_backward(slug, spec["config"])


def test_tr_grpo_weights_are_active_not_collapsed_to_one() -> None:
    # Low-prob token (p=0.05) -> w=1.0; medium-prob (p=0.20) -> w in (1.0, 1.4); high-prob (p=0.90) -> w=1.4
    probs = torch.tensor([[0.05, 0.20, 0.90]])
    log_probs = torch.log(probs)
    w = _compute_tr_token_weights(
        log_probs,
        config=None,
        composer_dict={"tr_alpha": 2.0, "tr_tau": 9.0, "tr_mu": 0.25, "tr_l": 1.0, "tr_u": 1.4},
    )
    assert w[0, 0].item() == pytest.approx(1.0)
    assert 1.05 < w[0, 1].item() < 1.38
    assert w[0, 2].item() == pytest.approx(1.4)


def test_dr_grpo_token_sum_uses_constant_max_tokens_divisor() -> None:
    agg = TokenSumAggregation()
    # Two sequences: short (2 valid tokens) and long (8 valid tokens), same per-token loss = 1.0, T = 10
    loss_mat = torch.ones((2, 10))
    mask = torch.zeros((2, 10))
    mask[0, :2] = 1.0
    mask[1, :8] = 1.0
    # Unbiased Dr.GRPO: ((2/10) + (8/10)) / 2 = 0.5 (constant divisor 10 -> zero length bias, O(1) scale!)
    out = agg.aggregate(loss_mat, mask)
    assert out.item() == pytest.approx(0.5)


def test_dra_math_accepts_omegaconf_dictconfig_and_negative_cosine_smi_stays_positive() -> None:
    omega_components = OmegaConf.create({"format": 1.0, "cosine": 2.0})
    res = dra_math.compute_score(
        data_source="math",
        solution_str="<think>step\n</think>\n\\boxed{42}",
        ground_truth="42",
        reward_components=omega_components,
    )
    assert res["acc"] == 1.0
    assert res["composer_correctness"] == 1.0
    assert res["dra_format_reward"] == 1.0

    # Official xiwenc1/DRA-GRPO (grpo.py:78): format=1.0 + 2*cosine_wrong([-0.5, 0.0]) stays >= 0.0
    wrong_res = dra_math.compute_score(
        data_source="math",
        solution_str="<think>wrong reasoning\n</think>\n\\boxed{99}",
        ground_truth="42",
        reward_components=omega_components,
    )
    assert wrong_res["acc"] == 0.0
    assert wrong_res["score"] >= 0.0

    # Verify dra_grpo.yaml & dra_dr_grpo.yaml preserve native dataset verifier and avoid negative-reward inversion
    dra_grpo_cfg = yaml.safe_load((REPO_ROOT / "configs" / "papers" / "dra_grpo.yaml").read_text(encoding="utf-8"))
    dra_dr_cfg = yaml.safe_load((REPO_ROOT / "configs" / "papers" / "dra_dr_grpo.yaml").read_text(encoding="utf-8"))
    assert "custom_reward_function" not in dra_grpo_cfg
    assert "custom_reward_function" not in dra_dr_cfg
    assert dra_grpo_cfg["composer"]["diversity_reward_source"] == "correctness"
    assert dra_dr_cfg["composer"]["diversity_reward_source"] == "correctness"
    assert composer_needs_reference_policy(OmegaConf.create(dra_grpo_cfg)) is True
    assert composer_needs_reference_policy(OmegaConf.create(dra_dr_cfg)) is False

    # Even with signed {-1, +1} raw rewards (math_dapo), diversity_reward_source='correctness' keeps wrong=0 (no sign flip)
    # and strictly rewards unique correct solutions (1.0) over duplicate correct copies (0.5).
    mask = torch.ones((4, 4), dtype=torch.float32)
    signed_token_rewards = torch.zeros((4, 4), dtype=torch.float32)
    signed_token_rewards[:, 3] = torch.tensor([-1.0, 1.0, 1.0, 1.0])
    hid = torch.zeros((4, 4, 3), dtype=torch.float32)
    hid[0, :, :] = torch.tensor([1.0, 0.0, 0.0])  # wrong
    hid[1, :, :] = torch.tensor([0.0, 1.0, 0.0])  # correct copy A
    hid[2, :, :] = torch.tensor([0.0, 1.0, 0.0])  # correct copy B (identical to A -> SMI=1 -> 0.5)
    hid[3, :, :] = torch.tensor([0.0, 0.0, 1.0])  # unique correct C (orthogonal -> SMI=0 -> 1.0)
    batch = _MockBatch(
        batch={
            "token_level_rewards": signed_token_rewards,
            "response_mask": mask,
            "hidden_states": hid,
            "response_hidden_states": hid,
        },
        non_tensor_batch={"uid": np.array(["q0"] * 4, dtype=object)},
        meta_info={},
    )
    out_batch = composer_compute_advantage(
        batch,
        adv_estimator="grpo",
        num_repeat=4,
        norm_adv_by_std_in_grpo=True,
        config={
            "reward_pipeline": ["diversity_adjusted"],
            "diversity_reward_source": "correctness",
            "diversity_embedding_source": "actor_hidden",
            "diversity_epsilon": 1e-6,
        },
    )
    adj_seq = out_batch.batch["composer_dra_adjusted_rewards"]
    assert torch.allclose(adj_seq, torch.tensor([0.0, 0.5, 0.5, 1.0]), atol=1e-5)

    # Opposite hidden vectors have cosine = -1.0; clamped non-negative SMI keeps weight = 1.0 (never negative or inf!)
    rewards = torch.tensor([[1.0, 1.0]])
    opposite_emb = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    adj, weights, smi = DiversityAdjustedRewardCalculator(rewards, opposite_emb).compute_adjustment()
    assert torch.all(weights > 0.0) and torch.all(weights <= 1.0)
    assert torch.allclose(adj, rewards, atol=1e-5)


def test_tic_grpo_clip_does_not_fallthrough_to_actor_config_0_2() -> None:
    # Even when composer_dict omits clip_ratio_high and ActorConfig.clip_ratio_high == 0.2,
    # clip_trajectory must cap at 1 + clip_ratio = 1.2 (NEVER 0.2!).
    from grpo_composer.integrations.verl.clip_registery import clip_trajectory

    comp = {"clip_mode": "trajectory", "clip_ratio": 0.2}
    set_composer_config(comp)
    actor_cfg = SimpleNamespace(clip_ratio=0.2, clip_ratio_high=0.2)
    lp = torch.zeros((2, 4))
    old_lp = torch.zeros((2, 4))
    mask = torch.ones((2, 4))
    clipped = clip_trajectory(torch.ones((2, 4)), old_lp, lp, mask, actor_cfg, composer_config=comp)
    # On-policy ratio is 1.0 -> must stay 1.0, NOT get crushed to 0.2!
    assert torch.allclose(clipped, torch.ones((2, 1)))


def test_info_grpo_loss_averages_branch_sums_over_prompts_only() -> None:
    cfg = OmegaConf.load(REPO_ROOT / "configs/papers/info_grpo.yaml")
    mask = torch.tensor([[1.0, 0.0]] * 4 + [[1.0, 1.0]] * 8 + [[1.0, 0.0]] * 4)
    entropy = torch.ones_like(mask, requires_grad=True)
    lp = torch.zeros_like(mask)
    try:
        loss, metrics = compute_composer_loss(
            lp, lp, torch.zeros_like(mask), mask, config={}, composer_config=dict(cfg.composer),
            rollout_n=8, entropy=entropy,
        )
    finally:
        set_composer_config({})

    # Prompt 1: H_ori=4, H_aug=8. Prompt 2: H_ori=8, H_aug=4.
    assert metrics["actor/info_h_ori"] == pytest.approx(6.0)
    assert metrics["actor/info_h_aug"] == pytest.approx(6.0)
    assert loss.item() == pytest.approx((0.005 * (8 - 0.5 * 4) + 0.005 * (4 - 0.5 * 8)) / 2)
    loss.backward()
    weights = torch.tensor([-0.5] * 4 + [1.0] * 4).repeat(2)
    torch.testing.assert_close(entropy.grad, 0.005 * weights[:, None] * mask / 2)


@pytest.mark.parametrize("entropy", [None, torch.ones(4, 4)])
def test_info_grpo_loss_requires_token_aligned_entropy(entropy: torch.Tensor | None) -> None:
    cfg = OmegaConf.load(REPO_ROOT / "configs/papers/info_grpo.yaml")
    lp = torch.zeros(8, 2)
    try:
        with pytest.raises(ValueError, match="categorical entropy"):
            compute_composer_loss(
                lp, lp, lp, torch.ones_like(lp), config={}, composer_config=dict(cfg.composer),
                rollout_n=8, entropy=entropy,
            )
    finally:
        set_composer_config({})


def test_info_grpo_latent_seed_width_is_deterministic_across_dapo_gen_batches() -> None:
    class _FakeTokenizer:
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Mimic Qwen2.5 where "10" produces 1 extra digit token vs "1".."9"
            return [100 + ord(c) for c in text]

    tok = _FakeTokenizer()
    widths = set()
    for _ in range(15):
        b = _MockBatch(
            batch={
                "input_ids": torch.tensor([[1, 2, 3, 4]] * 8, dtype=torch.long),
                "attention_mask": torch.ones((8, 4), dtype=torch.long),
                "position_ids": torch.arange(4).unsqueeze(0).repeat(8, 1),
            },
            non_tensor_batch={"raw_prompt_ids": np.array([[1, 2, 3, 4]] * 8, dtype=object)},
            meta_info={"rollout_n": 8},
        )
        out = _inject_latent_seeds(b, tok, {"info_num_latents": 10, "info_seed_template": "\nSeed {z}"})
        widths.add(out.batch["input_ids"].shape[1])

    # Every generation batch MUST produce identical padded sequence width so DataProto.concat never crashes!
    assert len(widths) == 1


def test_custom_reward_scorers_gdpo_amir_posterior_smoke() -> None:
    g = gdpo_math.compute_score("gsm8k", "work\n#### 18", "18")
    assert g["composer_correctness"] == 1.0

    a = amir_xml.compute_score(
        "amir_gsm8k",
        "<think>9*2=18</think><answer>\\boxed{18}</answer><analysis>sure</analysis><confidence>0.9</confidence>",
        "18",
        calibration=True,
    )
    assert a["composer_correctness"] == 1.0 and a["score"] > 2.0

    p = posterior.compute_score(
        "posterior_math",
        "<think>Let us solve step by step. First 9 * 2 = 18.</think><answer>\\boxed{18}</answer>",
        "18",
        format_mode="think_answer_tags",
        outcome_mode="math",
        thinking_mode="heuristic",
    )
    assert p["composer_outcome_rewards"] == 1.0
    assert p["composer_format_rewards"] == 1.0
    assert p["composer_thinking_rewards"] > 0.0


def test_dapo_math_17k_native_verl_schema_extraction_and_math_dapo_scoring() -> None:
    from scripts.prepare_dataset import _extract_dapo_prompt_and_answer
    from verl.utils.reward_score import default_compute_score

    # Exact Row-0 structure streamed from BytedTsinghua-SIA/DAPO-Math-17k
    native_row = {
        "data_source": "math_dapo",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "Solve the following math problem step by step. The last line of your "
                    "response should be of the form Answer: $Answer (without quotes) where "
                    "$Answer is the answer to the problem.\n\nIn triangle ABC..."
                ),
            }
        ],
        "ability": "MATH",
        "reward_model": {"ground_truth": "34", "style": "rule-lighteval/MATH_v2"},
        "extra_info": {"index": "9a9b6eb4"},
    }
    msgs, plain_text, gt = _extract_dapo_prompt_and_answer(native_row)
    assert msgs is not None and len(msgs) == 1 and msgs[0]["role"] == "user"
    assert not msgs[0]["content"].startswith("[{")
    assert "Answer: $Answer" in msgs[0]["content"]
    assert "In triangle ABC" in plain_text
    assert gt == "34"

    # Verify veRL's math_dapo default_compute_score actually scores Answer: 34 as +1.0 and wrong as -1.0
    ok_score = default_compute_score("math_dapo", "Therefore the result is:\nAnswer: 34", gt)
    bad_score = default_compute_score("math_dapo", "Therefore the result is:\nAnswer: 99", gt)
    assert ok_score["score"] == 1.0 and ok_score["acc"] is True
    assert bad_score["score"] == -1.0 and bad_score["acc"] is False


def test_dapo_math_17k_dedup_prevents_leakage_and_invalidates_stale_cache(tmp_path, monkeypatch) -> None:
    import pyarrow.parquet as pq
    from datasets import Dataset
    import scripts.prepare_dataset as prep

    # Simulate upstream BytedTsinghua-SIA/DAPO-Math-17k: 40 unique problems repeated 10x = 400 rows
    unique_rows = [
        {
            "data_source": "math_dapo",
            "prompt": [{"role": "user", "content": f"Solve problem #{i}: x + {i} = {2*i}. Answer: $Answer"}],
            "ability": "MATH",
            "reward_model": {"ground_truth": str(i), "style": "rule-lighteval/MATH_v2"},
            "extra_info": {"index": f"id-{i}"},
        }
        for i in range(40)
    ]
    duplicated = unique_rows * 10
    raw_ds = Dataset.from_list(duplicated)
    assert len(raw_ds) == 400

    # 1. Deduplication collapses 400 -> 40 unique problems cleanly
    deduped = prep._deduplicate_dapo_dataset(raw_ds)
    assert len(deduped) == 40

    # 2. Fallback path for plain-string prompts also deduplicates cleanly
    str_ds = Dataset.from_list([{"prompt": f"Problem {i % 5}", "answer": str(i % 5)} for i in range(25)])
    assert len(prep._deduplicate_dapo_dataset(str_ds)) == 5

    # 3. Stale un-deduplicated or corrupted cache is rejected and auto-regenerated
    out_dir = tmp_path / "dapo_math_17k"
    out_dir.mkdir(parents=True)
    stale_train = out_dir / "train_dapo_math.parquet"
    stale_val = out_dir / "test_dapo_math.parquet"

    # Write a stale cache with empty ground_truth (pre-479e719 corruption)
    corrupt_ds = Dataset.from_list(
        [{"prompt": [{"role": "user", "content": "[{'content': 'bad'}]"}], "reward_model": {"ground_truth": ""}}] * 5
    )
    corrupt_ds.to_parquet(str(stale_train))
    corrupt_ds.to_parquet(str(stale_val))
    assert not prep._dapo_cache_is_valid(stale_train, stale_val)

    # Monkeypatch load_dataset and verify _prepare_dapo_math_17k_dataset regenerates cleanly with zero leakage
    monkeypatch.setattr(prep, "load_dataset", lambda *args, **kwargs: raw_ds)
    train_p, val_p = prep._prepare_dapo_math_17k_dataset(out_dir)
    assert prep._dapo_cache_is_valid(Path(train_p), Path(val_p))

    # Oversized cache (> max_train_rows) must also fail validation
    assert not prep._dapo_cache_is_valid(Path(train_p), Path(val_p), max_train_rows=10)

    train_rows = pq.read_table(train_p).to_pylist()
    val_rows = pq.read_table(val_p).to_pylist()
    assert len(train_rows) + len(val_rows) == 40
    train_prompts = {r["prompt"][0]["content"] for r in train_rows}
    val_prompts = {r["prompt"][0]["content"] for r in val_rows}
    assert len(train_prompts) == len(train_rows)
    assert len(val_prompts) == len(val_rows)
    assert train_prompts.isdisjoint(val_prompts)


def test_amir_grpo_xml_acc_config_and_multi_dataset_wrappers(tmp_path: Path, monkeypatch) -> None:
    import pyarrow.parquet as pq
    from datasets import Dataset, DatasetDict
    import scripts.prepare_dataset as prep

    # 1. amir_xml.compute_score exposes 'acc' for veRL val-core Pass@1 logging
    ok = amir_xml.compute_score(
        "amir_gsm8k", "<think>2+2=4</think>\n<answer>\\boxed{4}</answer>", "4"
    )
    bad = amir_xml.compute_score(
        "amir_gsm8k", "<think>2+2=5</think>\n<answer>\\boxed{5}</answer>", "4"
    )
    assert ok["acc"] == 1.0 and ok["score"] > 2.5
    assert bad["acc"] == 0.0 and bad["score"] < 1.0
    assert ok["score"] - bad["score"] > 1.5  # exceeds official delta_reward=1.5

    # 2. amir_grpo.yaml matches official reg_coef/delta_reward/k3 KL and does not hardcode data.preset
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "papers" / "amir_grpo.yaml").read_text(encoding="utf-8"))
    assert "data" not in cfg or "preset" not in (cfg.get("data") or {})
    assert cfg["actor_rollout_ref"]["actor"]["kl_loss_coef"] == pytest.approx(0.01)
    assert cfg["actor_rollout_ref"]["actor"]["kl_loss_type"] == "low_var_kl"
    assert cfg["composer"]["reg_coef"] == pytest.approx(0.02)
    assert cfg["composer"]["delta_reward"] == pytest.approx(1.5)

    # 3. amir_math wraps MATH-Hard with AMIR XML system prompt
    fake_math = DatasetDict(
        {
            "train": Dataset.from_list([{"problem": "Compute 3+4.", "solution": "We get \\boxed{7}."}]),
            "test": Dataset.from_list([{"problem": "Compute 5+6.", "solution": "We get \\boxed{11}."}]),
        }
    )
    monkeypatch.setattr(prep, "load_dataset", lambda *a, **k: fake_math)
    tr_p, va_p = prep._prepare_amir_math_dataset(tmp_path / "amir_math", calibration=False)
    tr_row = pq.read_table(tr_p).to_pylist()[0]
    assert tr_row["data_source"] == "amir_math"
    assert tr_row["prompt"][0]["role"] == "system" and "<think>" in tr_row["prompt"][0]["content"]
    assert tr_row["prompt"][1] == {"role": "user", "content": "Compute 3+4."}
    assert tr_row["reward_model"]["ground_truth"] == "7"

    # 4. amir_dapo_math_17k deduplicates AND strips conflicting `Answer: $Answer` boilerplate
    dapo_rows = [
        {
            "data_source": "math_dapo",
            "prompt": [
                {
                    "role": "user",
                    "content": (
                        "Solve the following math problem step by step. The last line of your "
                        "response should be of the form Answer: $Answer (without quotes) where "
                        f"$Answer is the answer to the problem.\n\nFind x for #{i}.\n\n"
                        'Remember to put your answer on its own line after "Answer:".'
                    ),
                }
            ],
            "reward_model": {"ground_truth": str(i)},
        }
        for i in range(20)
    ] * 4
    monkeypatch.setattr(prep, "load_dataset", lambda *a, **k: Dataset.from_list(dapo_rows))
    tr_dp, va_dp = prep._prepare_amir_dapo_math_17k_dataset(tmp_path / "amir_dapo", calibration=False)
    tr_dp_rows = pq.read_table(tr_dp).to_pylist()
    va_dp_rows = pq.read_table(va_dp).to_pylist()
    assert len(tr_dp_rows) + len(va_dp_rows) == 20
    assert tr_dp_rows[0]["data_source"] == "amir_dapo_math_17k"
    assert tr_dp_rows[0]["prompt"][0]["role"] == "system" and "<answer>" in tr_dp_rows[0]["prompt"][0]["content"]
    assert "Answer: $Answer" not in tr_dp_rows[0]["prompt"][1]["content"]
    assert "Find x for #" in tr_dp_rows[0]["prompt"][1]["content"]


def test_grpo_fp64_constant_group_zero_guard_prevents_float32_ulp_phantom_advantage() -> None:
    # Non-binary identical rewards (e.g., AMIR's 2.8 across G=7/8/9/11/13) triggered
    # float32 ULP drift in veRL's compute_grpo_outcome_advantage: (x - mean)/(std + 1e-6) ≈ ±0.19!
    for group_size in (7, 8, 9, 11, 13):
        for val in (2.8, 2.3, 0.8, 0.275, 1.3):
            mask = torch.ones((group_size, 6), dtype=torch.float32)
            tok_r = torch.zeros((group_size, 6), dtype=torch.float32)
            tok_r[:, 5] = float(val)
            batch = _MockBatch(
                batch={"token_level_rewards": tok_r, "response_mask": mask},
                non_tensor_batch={"uid": np.array(["q0"] * group_size, dtype=object)},
                meta_info={},
            )
            out = composer_compute_advantage(
                batch,
                adv_estimator="grpo",
                num_repeat=group_size,
                norm_adv_by_std_in_grpo=True,
                config={},
            )
            assert torch.all(out.batch["advantages"] == 0.0), (
                f"Expected exact 0.0 advantage for constant group (G={group_size}, val={val}), "
                f"got {out.batch['advantages'][:, 0].tolist()}"
            )

    # Also verify exact match with standard GRPO on mixed groups (sum_i A_i == 0)
    mask = torch.ones((8, 6), dtype=torch.float32)
    tok_r = torch.zeros((8, 6), dtype=torch.float32)
    tok_r[:6, 5] = 2.8
    tok_r[6:, 5] = 0.8
    batch = _MockBatch(
        batch={"token_level_rewards": tok_r, "response_mask": mask},
        non_tensor_batch={"uid": np.array(["q0"] * 8, dtype=object)},
        meta_info={},
    )
    out = composer_compute_advantage(
        batch,
        adv_estimator="grpo",
        num_repeat=8,
        norm_adv_by_std_in_grpo=True,
        config={},
    )
    seq_adv = out.batch["advantages"][:, 0]
    assert abs(seq_adv.sum().item()) < 1e-6
    assert (seq_adv[:6] > 0.0).all() and (seq_adv[6:] < 0.0).all()



