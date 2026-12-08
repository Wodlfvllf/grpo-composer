"""DARO difficulty-weighted aggregation."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn

from .base import AggregationFunction


class DifficultyWeightedAggregation(AggregationFunction):
    def __init__(
        self,
        num_bins: int = 10,
        weight_c: float = 1.0,
        epsilon: float = 1e-8,
        *,
        learnable: bool = False,
        init_weight: float = 1.0,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.weight_c = weight_c
        self.epsilon = epsilon
        self.learnable = learnable
        self.init_weight = init_weight
        self.weight_params: nn.Parameter | None = None
        if learnable:
            self.weight_params = nn.Parameter(torch.full((num_bins,), float(init_weight)))

    @staticmethod
    def _debug_enabled() -> bool:
        return os.environ.get("GRPO_COMPOSER_DEBUG") == "1"

    @staticmethod
    def _debug_max_rows() -> int:
        raw = os.environ.get("GRPO_COMPOSER_DEBUG_MAX_ROWS", "8")
        try:
            return max(1, int(raw))
        except ValueError:
            return 8

    @staticmethod
    def _preview_1d(tensor: torch.Tensor, n: int) -> list[float]:
        flat = tensor.reshape(-1)[:n].detach().cpu().tolist()
        return [float(x) for x in flat]

    def _resolve_weights(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.learnable and self.weight_params is not None:
            return F.softplus(self.weight_params.to(device=device, dtype=dtype)) + self.epsilon
        return torch.full((self.num_bins,), float(self.weight_c), device=device, dtype=dtype)

    def aggregate(
        self,
        loss_per_token: torch.Tensor,          # (B, T)
        mask: torch.Tensor,                    # (B, T)
        mu_id_row: torch.Tensor | None = None,               # (B,)
        inv_group_tokens_row: torch.Tensor | None = None,    # (B,)
        active_mu_ids: torch.Tensor | None = None,           # (M,)
        **kwargs,
    ) -> torch.Tensor:
        if loss_per_token.shape != mask.shape:
            raise ValueError(f"loss/mask shape mismatch: {loss_per_token.shape} vs {mask.shape}")

        if mu_id_row is None:
            mu_id_row = kwargs.get("daro_mu_id_row")
        if inv_group_tokens_row is None:
            inv_group_tokens_row = kwargs.get("daro_inv_group_tokens_row")
        if active_mu_ids is None:
            active_mu_ids = kwargs.get("daro_active_mu_ids")

        if not isinstance(mu_id_row, torch.Tensor):
            raise ValueError("difficulty_weighted requires daro_mu_id_row (torch.Tensor [B])")
        if not isinstance(inv_group_tokens_row, torch.Tensor):
            raise ValueError("difficulty_weighted requires daro_inv_group_tokens_row (torch.Tensor [B])")
        if mu_id_row.ndim != 1 or mu_id_row.shape[0] != loss_per_token.shape[0]:
            raise ValueError(
                f"daro_mu_id_row must be 1D [B], got {tuple(mu_id_row.shape)} for B={loss_per_token.shape[0]}"
            )
        if inv_group_tokens_row.ndim != 1 or inv_group_tokens_row.shape[0] != loss_per_token.shape[0]:
            raise ValueError(
                "daro_inv_group_tokens_row must be 1D [B], got "
                f"{tuple(inv_group_tokens_row.shape)} for B={loss_per_token.shape[0]}"
            )

        device = loss_per_token.device
        dtype = loss_per_token.dtype
        mu_id_row = mu_id_row.to(device=device, dtype=torch.long)
        inv_group_tokens_row = inv_group_tokens_row.to(device=device, dtype=dtype)

        s_j = (loss_per_token * mask).sum(dim=-1)  # (B,)

        valid_rows = (
            (mu_id_row >= 0)
            & (mu_id_row < self.num_bins)
            & torch.isfinite(inv_group_tokens_row)
            & (inv_group_tokens_row > 0)
        )
        if valid_rows.any():
            mu_valid = mu_id_row[valid_rows]
            inv_valid = inv_group_tokens_row[valid_rows]
            s_valid = s_j[valid_rows]
        else:
            mu_valid = torch.empty((0,), device=device, dtype=torch.long)
            inv_valid = torch.empty((0,), device=device, dtype=dtype)
            s_valid = torch.empty((0,), device=device, dtype=dtype)

        if active_mu_ids is None:
            active_mu_ids = torch.unique(mu_valid, sorted=True)
        elif isinstance(active_mu_ids, torch.Tensor):
            active_mu_ids = active_mu_ids.to(device=device, dtype=torch.long).reshape(-1)
        else:
            active_mu_ids = torch.as_tensor(active_mu_ids, device=device, dtype=torch.long).reshape(-1)

        if active_mu_ids.numel() > 0:
            active_mu_ids = torch.unique(active_mu_ids, sorted=True)
            active_mu_ids = active_mu_ids[(active_mu_ids >= 0) & (active_mu_ids < self.num_bins)]

        all_weights = self._resolve_weights(device=device, dtype=dtype)
        weight_c = float(self.weight_c)

        if s_valid.numel() == 0:
            loss_main = s_j.sum() * 0.0
            loss_weight_fit = s_j.sum() * 0.0
        else:
            if self.learnable and self.weight_params is not None:
                # Decouple θ and w_μ gradients (DARO Eqs. 5-7):
                # - Policy θ sees positive detached weights sg[w_μ] * L_μ(θ).
                # - Weights w_μ minimize w_μ * |sg[L_μ(θ)]| - C * ln(w_μ), whose
                #   unique convex stationary point is w_μ* = C / |L_μ| > 0 even when
                #   the signed PPO surrogate L_μ(θ) is negative.
                row_weights_detached = all_weights.detach().index_select(0, mu_valid)
                loss_main = (row_weights_detached * inv_valid * s_valid).sum()

                bin_signed_loss = torch.zeros((self.num_bins,), device=device, dtype=dtype)
                bin_signed_loss.index_add_(0, mu_valid, (inv_valid * s_valid).detach())
                if active_mu_ids.numel() > 0:
                    active_weights_for_fit = all_weights.index_select(0, active_mu_ids)
                    active_loss_mag = (
                        bin_signed_loss.index_select(0, active_mu_ids).abs().clamp_min(self.epsilon)
                    )
                    loss_weight_fit = (active_weights_for_fit * active_loss_mag).sum()
                else:
                    loss_weight_fit = s_j.sum() * 0.0
            else:
                row_weights = all_weights.index_select(0, mu_valid)
                loss_main = (row_weights * inv_valid * s_valid).sum()
                loss_weight_fit = s_j.sum() * 0.0

        if active_mu_ids.numel() == 0:
            loss_reg = s_j.sum() * 0.0
        else:
            active_weights = all_weights.index_select(0, active_mu_ids)
            loss_reg = -weight_c * torch.log(active_weights).sum()

        main_loss_scale = kwargs.get("daro_main_loss_scale")
        if main_loss_scale is None:
            main_loss_scale = kwargs.get("composer_daro_main_loss_scale")

        log_weight_scale = kwargs.get("daro_log_weight_scale")
        if log_weight_scale is None:
            log_weight_scale = kwargs.get("composer_daro_log_weight_scale")

        if main_loss_scale is None:
            total_loss = loss_main + loss_weight_fit + loss_reg
        else:
            main_scale = torch.as_tensor(main_loss_scale, device=device, dtype=dtype)
            if main_scale.ndim != 0:
                raise ValueError("daro_main_loss_scale must be a scalar")
            if not torch.isfinite(main_scale) or float(main_scale.detach().item()) <= 0.0:
                raise ValueError(f"daro_main_loss_scale must be positive, got {main_loss_scale!r}")

            if log_weight_scale is None:
                reg_scale = main_scale
            else:
                reg_scale = torch.as_tensor(log_weight_scale, device=device, dtype=dtype)
                if reg_scale.ndim != 0:
                    raise ValueError("daro_log_weight_scale must be a scalar")
                if not torch.isfinite(reg_scale) or float(reg_scale.detach().item()) < 0.0:
                    raise ValueError(f"daro_log_weight_scale must be non-negative, got {log_weight_scale!r}")

            total_loss = ((loss_main + loss_weight_fit) / main_scale) + (loss_reg * (reg_scale / main_scale))

        if self._debug_enabled():
            preview_n = min(self._debug_max_rows(), int(loss_per_token.shape[0]))
            mu_preview = mu_id_row[:preview_n].detach().cpu().tolist()
            inv_preview = self._preview_1d(inv_group_tokens_row, preview_n)
            sj_preview = self._preview_1d(s_j, preview_n)
            if s_valid.numel() > 0:
                row_weights = all_weights.index_select(0, mu_valid)
                row_w_preview = self._preview_1d(row_weights, min(preview_n, int(row_weights.shape[0])))
            else:
                row_w_preview = []
            if active_mu_ids.numel() > 0:
                active_weights = all_weights.index_select(0, active_mu_ids)
                active_w_preview = self._preview_1d(active_weights, int(active_weights.shape[0]))
            else:
                active_w_preview = []
            print(
                "[composer-debug][difficulty_weighted] "
                f"B={loss_per_token.shape[0]} active_rows={int(valid_rows.sum().item())} "
                f"active_bins={active_mu_ids.detach().cpu().tolist()} "
                f"learnable={self.learnable}"
            )
            print(
                "[composer-debug][difficulty_weighted] "
                f"inputs: loss_shape={tuple(loss_per_token.shape)} mask_shape={tuple(mask.shape)} "
                f"mu_shape={tuple(mu_id_row.shape)} inv_shape={tuple(inv_group_tokens_row.shape)}"
            )
            print(
                "[composer-debug][difficulty_weighted] "
                f"preview: mu_id_row[:{preview_n}]={mu_preview} "
                f"inv_N_row[:{preview_n}]={inv_preview} "
                f"s_j[:{preview_n}]={sj_preview}"
            )
            print(
                "[composer-debug][difficulty_weighted] "
                f"weights: row_w_preview={row_w_preview} active_w={active_w_preview}"
            )
            print(
                "[composer-debug][difficulty_weighted] "
                f"loss_main={float(loss_main.detach().item()):.6f} "
                f"loss_reg={float(loss_reg.detach().item()):.6f} "
                f"total={float(total_loss.detach().item()):.6f}"
            )

        return total_loss
