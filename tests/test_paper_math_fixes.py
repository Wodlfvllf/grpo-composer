from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from grpo_composer.core.advantages.kalman import KalmanAdvantageFunction
from grpo_composer.core.advantages.novelty_sharpening import NoveltySharpeningAdvantageFunction
from grpo_composer.core.advantages.stratified import StratifiedAdvantageFunction
from grpo_composer.core.aggregation.difficulty_weighted import DifficultyWeightedAggregation
from grpo_composer.core.regularizers.mutual_information import MutualInformationRegularizer
from grpo_composer.core.regularizers.preference import PreferenceRegularizer
from grpo_composer.core.rewards.frequency_aware import FrequencyAwareRewardCalculator
from grpo_composer.core.rewards.rts_based import RTSRewardCalculator


class _MockData:
    def __init__(self, batch: dict, non_tensor_batch: dict | None = None, meta_info: dict | None = None) -> None:
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch or {}
        self.meta_info = meta_info or {}


def test_sgpo_rts_reward_is_monotone_increasing_in_rts() -> None:
    calc = RTSRewardCalculator(beta=10.0, gamma=0.5)
    correctness = torch.tensor([[0.0, 0.0, 1.0]])
    rts_scores = torch.tensor([[0.1, 0.9, 0.2]])

    rewards = calc.compute_rewards(correctness, rts_scores)

    assert rewards[0, 2].item() == pytest.approx(1.0)
    # Higher RTS on wrong answers MUST yield strictly higher partial credit!
    assert rewards[0, 1].item() > 0.9
    assert rewards[0, 0].item() < 0.1
    assert rewards[0, 1].item() > rewards[0, 0].item()


def test_gapo_frequency_reward_boosts_rare_valid_items_above_one() -> None:
    # V has L=4 valid items => uniform target u = 0.25.
    # Completions: "a" appears 3/4 times (f=0.75 > 0.25 -> penalized to 0.5),
    # "b" appears 1/4 times (f=0.25 == u -> 1.0),
    # and in a 2-sample group ["a", "a"] (f_a=1.0), unseen valid item "b" in stats has f_b=0 -> 1.25 > 1.0!
    calc = FrequencyAwareRewardCalculator(
        completions=["a", "a", "a", "c", "invalid"],
        valid_set={"a", "b", "c", "d"},
        invalid_penalty=-1.0,
    )
    # Valid completions: ["a", "a", "a", "c"] -> f_a = 0.75, f_c = 0.25, u = 0.25
    rewards = calc.compute_rewards()
    assert rewards[0].item() == pytest.approx(0.5)
    assert rewards[3].item() == pytest.approx(1.0)
    assert rewards[4].item() == pytest.approx(-1.0)

    # Under-sampled valid item (f = 1/5 = 0.20 < u = 0.50 for L=2) must get reward > 1.0!
    calc2 = FrequencyAwareRewardCalculator(
        completions=["rare", "common", "common", "common", "common"],
        valid_set={"rare", "common"},
    )
    r2 = calc2.compute_rewards()
    assert r2[0].item() == pytest.approx(1.0 - (0.20 - 0.50))  # 1.30 > 1.0!
    assert r2[1].item() == pytest.approx(1.0 - (0.80 - 0.50))  # 0.70 < 1.0!


def test_krpo_kalman_runs_intra_prompt_and_resets_per_prompt() -> None:
    fn = KalmanAdvantageFunction(process_noise=1e-5, measurement_noise=1e-2, init_x=0.0, init_P=1.0)
    # Prompt 0 and Prompt 1 have identical rollout sequences in a batch alongside a different Prompt 2:
    rewards = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    )
    adv_batch = fn.compute_advantages(rewards)
    adv_single = fn.compute_advantages(rewards[[0]])

    # No cross-prompt or cross-call state leakage!
    assert torch.allclose(adv_batch[0], adv_batch[2])
    assert torch.allclose(adv_batch[0], adv_single[0])
    assert torch.isfinite(adv_batch).all()


def test_stratified_grpo_handles_singleton_stratum_without_nan() -> None:
    fn = StratifiedAdvantageFunction(alpha=0.8, epsilon=1e-8)
    # Stratum 2 has only n_k = 1 sample!
    rewards = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    strata = torch.tensor([[0, 0, 1, 2]])  # strata 1 and 2 are singletons!

    adv = fn.compute_advantages(rewards, strata)
    assert torch.isfinite(adv).all()
    # Singleton strata have A_SAN = 0, so A_blend = (1 - 0.8) * A_GN != 0
    assert adv[0, 3].item() > 0.0
    assert adv[0, 2].item() < 0.0


def test_xrpo_novelty_sharpening_gates_on_full_reward_and_masks_padding() -> None:
    fn = NoveltySharpeningAdvantageFunction(
        lambda_novelty=2.5,
        kappa_clip=0.5,
        full_reward_threshold=1.0,
    )
    # 4 rollouts: 0=wrong & novel, 1=wrong & common, 2=correct & novel, 3=correct & common
    rewards = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    log_probs = torch.tensor(
        [
            [
                [-3.0, 0.0, 0.0],   # 1 active token (-3.0), 2 pad zeros
                [-0.2, -0.2, -0.2], # 3 active tokens (-0.2)
                [-2.5, 0.0, 0.0],   # 1 active token (-2.5), 2 pad zeros
                [-0.1, -0.1, -0.1], # 3 active tokens (-0.1)
            ]
        ]
    )
    mask = torch.tensor(
        [
            [
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ]
        ]
    )

    adv = fn.compute_advantages(rewards, log_probs, response_mask=mask)
    base_mean = rewards.mean(dim=-1, keepdim=True)
    base_std = rewards.std(dim=-1, keepdim=True) + 1e-8
    base_adv = (rewards - base_mean) / base_std

    # Wrong rollouts (indices 0 and 1) MUST NOT get any positive novelty boost!
    assert torch.allclose(adv[0, :2], base_adv[0, :2])
    # Novel correct rollout (index 2) MUST be boosted above common correct rollout (index 3)!
    assert adv[0, 2].item() > base_adv[0, 2].item()
    assert adv[0, 2].item() <= (1.0 + 0.5) * base_adv[0, 2].item() + 1e-6


@pytest.mark.parametrize("signed_loss", [-2.0, 0.0, 2.0])
def test_daro_joint_signed_objective_and_gradients(signed_loss: float) -> None:
    agg = DifficultyWeightedAggregation(num_bins=4, weight_c=1.0, learnable=True, init_weight=2.0)
    loss_per_token = torch.full((2, 2), signed_loss, requires_grad=True)
    mask = torch.ones_like(loss_per_token)
    mu_id_row = torch.tensor([1, 1])
    inv_group_tokens_row = torch.tensor([0.25, 0.25])

    total = agg.aggregate(
        loss_per_token,
        mask,
        mu_id_row=mu_id_row,
        inv_group_tokens_row=inv_group_tokens_row,
        active_mu_ids=torch.tensor([1]),
    )
    total.backward()
    assert agg.weight_params is not None and agg.weight_params.grad is not None
    w = np.logaddexp(0, 2.0) + agg.epsilon
    assert total.item() == pytest.approx(w * signed_loss - np.log(w))
    assert agg.weight_params.grad[1].item() == pytest.approx((signed_loss - 1 / w) / (1 + np.exp(-2)))
    torch.testing.assert_close(loss_per_token.grad, torch.full_like(loss_per_token, w / 4))
    assert agg.weight_params.grad[0].item() == pytest.approx(0.0)


def test_amir_preference_averages_over_valid_pairs_ignoring_zero_pair_groups() -> None:
    reg = PreferenceRegularizer(beta_dpo=1.0, delta_reward=0.0)
    # Group A has 1 valid pair (reward 1 > 0); Group B has tied rewards (0 valid pairs).
    log_probs = torch.tensor([[1.0], [0.0], [-0.5], [-0.5]])
    ref_log_probs = torch.zeros_like(log_probs)
    rewards = torch.tensor([1.0, 0.0, 1.0, 1.0])
    mask = torch.ones_like(log_probs)
    uid = ["a", "a", "b", "b"]

    loss_with_tied_group = reg.compute_regularization(
        log_probs=log_probs,
        ref_log_probs=ref_log_probs,
        rewards=rewards,
        mask=mask,
        uid=uid,
        rollout_n=2,
    )
    loss_only_group_a = reg.compute_regularization(
        log_probs=log_probs[:2],
        ref_log_probs=ref_log_probs[:2],
        rewards=rewards[:2],
        mask=mask[:2],
        uid=["a", "a"],
        rollout_n=2,
    )
    assert torch.allclose(loss_with_tied_group, loss_only_group_a)


def test_info_grpo_regularizer_uses_categorical_entropy_with_gradients() -> None:
    reg = MutualInformationRegularizer(alpha=0.5, detach_ori_entropy=False)
    mask = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    mask_aug = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    entropy_ori = torch.full((2, 3), 1.2, requires_grad=True)
    entropy_aug = torch.full((2, 3), 0.7, requires_grad=True)
    dummy_lp = torch.zeros((2, 3))

    loss = reg.compute_regularization(
        log_probs=dummy_lp,
        ref_log_probs=dummy_lp,
        mask=mask,
        mask_aug=mask_aug,
        entropy=entropy_ori,
        entropy_aug=entropy_aug,
    )
    assert loss.item() == pytest.approx(5 * 0.7 - 0.5 * 4 * 1.2)
    loss.backward()
    torch.testing.assert_close(entropy_ori.grad, -0.5 * mask)
    torch.testing.assert_close(entropy_aug.grad, mask_aug)


def test_info_grpo_does_not_substitute_sampled_log_probs_for_missing_entropy() -> None:
    lp = torch.full((2, 3), -1.0)
    mask = torch.ones_like(lp)
    with pytest.raises(ValueError, match="categorical entropy"):
        MutualInformationRegularizer().compute_regularization(
            log_probs=lp, ref_log_probs=lp, mask=mask, log_probs_aug=lp, mask_aug=mask,
            entropy=torch.ones_like(lp), entropy_aug=None,
        )


def test_grpo_lead_sample_std_and_independent_batched_lengths():
    from grpo_composer.core.rewards.length_dependent import LengthDependentRewardCalculator

    calc = LengthDependentRewardCalculator()
    groups = [[[1], [1, 2, 3], [0] * 50], [[1] * 9, [1] * 9, [1] * 9]]
    labels = torch.tensor([[1, 1, 0], [1, 1, 1]])
    z = 1 / (np.sqrt(2) + 1e-6)
    expected = torch.tensor([[np.exp(0.05 * z), np.exp(-0.05 * z), -1], [1, 1, 1]], dtype=torch.float32)
    torch.testing.assert_close(calc.compute_rewards(groups, labels), expected)
    torch.testing.assert_close(calc.compute_rewards(groups[0] + groups[1], labels), expected)


def test_grpo_lead_length_reward_groups_by_uid_and_rank_grpo_preserves_correctness() -> None:
    pytest.importorskip("verl")
    from grpo_composer.integrations.verl.advantages import compute_rank_enhanced_advantage
    from grpo_composer.integrations.verl.rewards_registry import (
        _apply_length_dependent_reward_transform,
        _apply_rank_enhanced_reward_transform,
    )

    # 1) GRPO-LEAD per-UID length standardization:
    # Prompt A has short correct responses (len 1 and 1 -> z=0 -> reward=1.0).
    # Prompt B has long correct responses (len 4 and 4 -> z=0 -> reward=1.0).
    # Under the old batch-wide bug, Prompt A got boosted >1 and Prompt B got penalized <1!
    mask = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    token_rewards = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
        ]
    )
    data = _MockData(
        batch={"response_mask": mask.clone(), "token_level_rewards": token_rewards.clone()},
        non_tensor_batch={"uid": np.array(["q1", "q1", "q2", "q2"], dtype=object)},
    )
    _apply_length_dependent_reward_transform(data, {"length_alpha": 0.2})
    assert torch.allclose(data.batch["composer_sequence_rewards"], torch.ones(4), atol=1e-6)

    # 2) RankGRPO correctness preservation under PRR ("reward" mode):
    # Rollout 0 is WRONG (reward=0) but has highest prob (rank 1 -> s_rank = 1.0 > 0!).
    # Rollout 1 is CORRECT (reward=1) but has lowest prob (rank 2 -> s_rank = 0.0).
    rank_mask = torch.ones((2, 2))
    rank_data = _MockData(
        batch={
            "response_mask": rank_mask,
            "token_level_rewards": torch.tensor([[0.0, 0.0], [0.5, 0.5]]),
            "old_log_probs": torch.tensor([[-0.1, -0.1], [-2.0, -2.0]]),
        },
        non_tensor_batch={"uid": np.array(["q1", "q1"], dtype=object)},
    )
    _apply_rank_enhanced_reward_transform(rank_data, {"ranking_method": "reward", "ranking_tau": 0.1})
    # Wrong rollout 0 has positive s_rank = 1.0, so unclipped A_0 > 0; ceiling xi_plus=0.001 MUST cap it!
    adv, _ = compute_rank_enhanced_advantage(
        token_level_rewards=rank_data.batch["token_level_rewards"],
        response_mask=rank_mask,
        index=rank_data.non_tensor_batch["uid"],
        config={"rank_xi_minus": -0.001, "rank_xi_plus": 0.001},
        correctness=rank_data.batch["composer_correctness"],
    )
    assert adv[0, 0].item() == pytest.approx(0.001, abs=1e-6)
    assert adv[1, 0].item() == pytest.approx(-0.001, abs=1e-6)


def test_tic_grpo_trajectory_clip_caps_both_signs_and_keeps_gradient() -> None:
    pytest.importorskip("verl")
    from grpo_composer.integrations.verl.losses import compute_composer_loss

    # Trajectory ratio = exp(((-0.1) - (-1.0)) * 2) = exp(1.8) ≈ 6.05 > clip_ratio_high = 1.28!
    old_log_prob = torch.full((2, 2), -1.0)
    log_prob = torch.full((2, 2), -0.1, requires_grad=True)
    # Row 0 has A > 0 (+1.0), Row 1 has A < 0 (-1.0)
    advantages = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    mask = torch.ones((2, 2))

    composer_cfg = {
        "clip_mode": "trajectory",
        "clip_ratio_high": 1.28,
        "agg_mode": "trajectory_level",
        "regularizer": "none",
        "reg_coef": 0.0,
    }
    loss, metrics = compute_composer_loss(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=mask,
        config={},
        composer_config=composer_cfg,
    )
    loss.backward()

    assert metrics["actor/pg_clipfrac"] == pytest.approx(1.0)
    assert log_prob.grad is not None
    # Both A > 0 and A < 0 rows MUST have capped non-zero gradient magnitude 1.28 / (B * Z_len) = 1.28 / (2 * 2) = 0.32!
    assert torch.allclose(log_prob.grad[0], torch.tensor([-0.32, -0.32]), atol=1e-5)
    assert torch.allclose(log_prob.grad[1], torch.tensor([0.32, 0.32]), atol=1e-5)


def test_info_grpo_seed_injection_updates_raw_prompt_ids_for_vllm() -> None:
    pytest.importorskip("verl")
    from hydra import compose, initialize

    from grpo_composer.integrations.verl.flow_plugins.info_grpo import _inject_latent_seeds
    from scripts.launcher_common import composer_yaml_to_overrides

    class _DummyTokenizer:
        pad_token_id = 0

        @staticmethod
        def encode(text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return list(text.encode())

    # 1 prompt repeated G_total = 4 times (2 ori + 2 aug)
    input_ids = torch.tensor([[0, 10, 11], [0, 10, 11], [0, 10, 11], [0, 10, 11]])
    attention_mask = torch.tensor([[0, 1, 1], [0, 1, 1], [0, 1, 1], [0, 1, 1]])
    raw_prompt_ids = np.empty(4, dtype=object)
    for i in range(4):
        raw_prompt_ids[i] = [10, 11]

    batch = _MockData(
        batch={"input_ids": input_ids, "attention_mask": attention_mask},
        non_tensor_batch={"raw_prompt_ids": raw_prompt_ids},
        meta_info={"rollout_n": 4},
    )
    recipe = Path(__file__).resolve().parents[1] / "configs/papers/info_grpo.yaml"
    with initialize(config_path=None, version_base=None):
        cfg = compose(overrides=composer_yaml_to_overrides(recipe))
    out = _inject_latent_seeds(batch, _DummyTokenizer(), dict(cfg.composer))

    for i, ids in enumerate(out.non_tensor_batch["raw_prompt_ids"]):
        z = out.non_tensor_batch["info_latent_id"][i]
        suffix = b"" if i < 2 else f"\nChoosing random seed {z}...".encode()
        assert ids == [10, 11, *suffix]
        active = out.batch["attention_mask"][i].bool()
        assert out.batch["input_ids"][i, active].tolist() == ids

