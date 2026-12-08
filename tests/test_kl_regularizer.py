from __future__ import annotations

import pytest
import torch

from grpo_composer.core.regularizers.kl_divergence import (
    KLDivergenceRegularizer,
    WeightedKLDivergenceRegularizer,
)


def test_kl_regularizer_uses_schulman_k3_and_retains_ref_gradient() -> None:
    log_probs = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    ref_log_probs = torch.tensor([[-0.5, -3.0]])
    mask = torch.ones_like(log_probs)

    regularizer = KLDivergenceRegularizer()
    loss = regularizer.compute_regularization(
        log_probs=log_probs,
        ref_log_probs=ref_log_probs,
        mask=mask,
    )

    delta = ref_log_probs - log_probs.detach()
    expected_tokens = torch.exp(delta) - delta - 1.0
    assert torch.all(expected_tokens >= 0.0)
    assert torch.allclose(loss, expected_tokens.mean())

    loss.backward()
    # d/d(log pi_theta) [pi_ref/pi_theta - (log pi_ref - log pi_theta) - 1]
    # = (1 - pi_ref / pi_theta) / T
    expected_grad = (1.0 - torch.exp(delta)) / 2.0
    assert log_probs.grad is not None
    assert torch.allclose(log_probs.grad, expected_grad)


def test_kl_regularizer_token_mean_vs_global_token_aggregation() -> None:
    # Sequence 0 has 1 valid token with large KL; sequence 1 has 3 valid tokens with zero KL;
    # sequence 2 is fully masked padding and must be ignored.
    log_probs = torch.tensor(
        [
            [-2.0, -9.0, -9.0],
            [-1.0, -1.0, -1.0],
            [-5.0, -5.0, -5.0],
        ]
    )
    ref_log_probs = torch.tensor(
        [
            [-1.0, 0.0, 0.0],
            [-1.0, -1.0, -1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    mask = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ]
    )

    k3_seq0 = torch.exp(torch.tensor(1.0)) - 1.0 - 1.0

    seq_mean_kl = KLDivergenceRegularizer(agg_mode="token_mean").compute_regularization(
        log_probs=log_probs,
        ref_log_probs=ref_log_probs,
        mask=mask,
    )
    global_tok_kl = KLDivergenceRegularizer(agg_mode="global_token").compute_regularization(
        log_probs=log_probs,
        ref_log_probs=ref_log_probs,
        mask=mask,
    )

    assert torch.allclose(seq_mean_kl, 0.5 * k3_seq0, atol=1e-6)
    assert torch.allclose(global_tok_kl, 0.25 * k3_seq0, atol=1e-6)


def test_weighted_kl_at_unit_weight_matches_global_token_schulman_k3() -> None:
    log_probs = torch.tensor([[-1.2, -0.4], [-2.1, -0.8]])
    ref_log_probs = torch.tensor([[-0.7, -0.9], [-1.5, -0.8]])
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    weights = torch.ones_like(log_probs)

    w_kl = WeightedKLDivergenceRegularizer().compute_regularization(
        log_probs=log_probs,
        ref_log_probs=ref_log_probs,
        mask=mask,
        weights=weights,
    )
    std_kl = KLDivergenceRegularizer(agg_mode="global_token").compute_regularization(
        log_probs=log_probs,
        ref_log_probs=ref_log_probs,
        mask=mask,
    )
    assert torch.allclose(w_kl, std_kl)


def test_reg_kl_and_weighted_kl_reject_missing_ref_log_prob_by_default() -> None:
    pytest.importorskip("verl")
    from grpo_composer.integrations.verl.regularisation_registery import reg_kl, reg_weighted_kl

    log_prob = torch.tensor([[-1.0, -0.5]])
    old_log_prob = torch.tensor([[-0.8, -0.6]])
    mask = torch.ones_like(log_prob)

    with pytest.raises(ValueError, match="requires reference log probabilities"):
        reg_kl(log_prob, old_log_prob, mask, config={})

    with pytest.raises(ValueError, match="requires reference log probabilities"):
        reg_weighted_kl(log_prob, old_log_prob, mask, config={})

    # Explicit opt-in fallback works only when requested.
    fallback_kl = reg_kl(
        log_prob,
        old_log_prob,
        mask,
        config={"allow_old_log_prob_kl_fallback": True},
    )
    assert fallback_kl.item() > 0.0


def test_composer_needs_reference_policy_detection() -> None:
    pytest.importorskip("verl")
    from grpo_composer.integrations.verl.entrypoint import composer_needs_reference_policy

    base_cfg = {
        "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}},
        "composer": {"regularizer": "kl", "reg_coef": 0.01},
    }
    assert composer_needs_reference_policy(base_cfg) is True

    no_kl_cfg = {
        "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}},
        "composer": {"regularizer": "none", "reg_coef": 0.0},
    }
    assert composer_needs_reference_policy(no_kl_cfg) is False

    zero_coef_cfg = {
        "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "composer"}}},
        "composer": {"regularizer": "kl", "reg_coef": 0.0},
    }
    assert composer_needs_reference_policy(zero_coef_cfg) is False

    vanilla_cfg = {
        "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "vanilla"}}},
        "composer": {"regularizer": "kl", "reg_coef": 0.01},
    }
    assert composer_needs_reference_policy(vanilla_cfg) is False


def test_task_runner_auto_registers_ref_policy_for_composer_kl() -> None:
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    from verl.trainer.ppo.ray_trainer import Role

    from grpo_composer.integrations.verl.entrypoint import ComposerTaskRunner

    class DummyRefWorker:
        pass

    cfg = OmegaConf.create(
        {
            "algorithm": {"use_kl_in_reward": False},
            "actor_rollout_ref": {
                "actor": {
                    "use_kl_loss": False,
                    "policy_loss": {"loss_mode": "composer"},
                }
            },
            "composer": {"regularizer": "kl", "reg_coef": 0.01},
        }
    )

    runner = ComposerTaskRunner()
    runner.add_ref_policy_worker(cfg, DummyRefWorker)

    assert Role.RefPolicy in runner.role_worker_mapping
    assert runner.mapping[Role.RefPolicy] == "global_pool"

