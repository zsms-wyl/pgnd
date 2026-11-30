"""无未来 GT 泄漏的预测协议、动作切分和基础指标。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch


@dataclass(frozen=True)
class ForecastInputs:
    """预测器唯一允许读取的内容。"""

    history: torch.Tensor
    future_controls: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        if self.history.ndim != 3 or self.history.shape[-1] != 3:
            raise ValueError("history 必须是 (H, N, 3)")
        if len(self.history) < 1:
            raise ValueError("history 至少包含一帧")

    @property
    def horizon(self) -> int:
        lengths = {len(value) for value in self.future_controls.values()}
        if not lengths:
            raise ValueError("future_controls 不能为空")
        if len(lengths) != 1:
            raise ValueError("所有 future_controls 必须有相同时间长度")
        return lengths.pop()


@dataclass(frozen=True)
class ForecastTargets:
    """仅由评估器持有，绝不传给预测器。"""

    future_states: torch.Tensor
    surface_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.future_states.ndim != 3 or self.future_states.shape[-1] != 3:
            raise ValueError("future_states 必须是 (K, N, 3)")
        if self.surface_mask is not None and self.surface_mask.shape != (
            self.future_states.shape[1],
        ):
            raise ValueError("surface_mask 必须是 (N,)")


@dataclass(frozen=True)
class ActionSplit:
    train_actions: tuple[str, ...]
    test_actions: tuple[str, ...]

    def __post_init__(self) -> None:
        train, test = set(self.train_actions), set(self.test_actions)
        if not train or not test:
            raise ValueError("训练和测试动作都不能为空")
        overlap = train & test
        if overlap:
            raise ValueError(f"动作切分存在泄漏: {sorted(overlap)}")


def leave_one_action_out(action_ids: Sequence[str]) -> list[ActionSplit]:
    unique = tuple(dict.fromkeys(action_ids))
    if len(unique) < 2:
        raise ValueError("leave-one-action-out 至少需要两个动作")
    return [
        ActionSplit(tuple(a for a in unique if a != held_out), (held_out,))
        for held_out in unique
    ]


Forecaster = Callable[[ForecastInputs], torch.Tensor]


def still_baseline(inputs: ForecastInputs) -> torch.Tensor:
    return inputs.history[-1:].expand(inputs.horizon, -1, -1).clone()


def constant_velocity_baseline(inputs: ForecastInputs) -> torch.Tensor:
    if len(inputs.history) < 2:
        return still_baseline(inputs)
    velocity = inputs.history[-1] - inputs.history[-2]
    steps = torch.arange(
        1,
        inputs.horizon + 1,
        dtype=inputs.history.dtype,
        device=inputs.history.device,
    )
    return inputs.history[-1] + steps[:, None, None] * velocity


def trajectory_metrics(
    prediction: torch.Tensor,
    inputs: ForecastInputs,
    targets: ForecastTargets,
    *,
    unit_scale: float = 1000.0,
) -> dict[str, float | list[float]]:
    gt = targets.future_states
    if prediction.shape != gt.shape:
        raise ValueError(f"预测形状 {tuple(prediction.shape)} != GT {tuple(gt.shape)}")
    mask = targets.surface_mask
    if mask is not None:
        mask = mask.to(device=gt.device, dtype=torch.bool)
        prediction = prediction[:, mask]
        gt = gt[:, mask]
        reference = inputs.history[-1, mask]
    else:
        reference = inputs.history[-1]

    error = torch.linalg.vector_norm(prediction - gt, dim=2)
    pred_disp = prediction - reference
    gt_disp = gt - reference
    pred_amp = torch.linalg.vector_norm(pred_disp, dim=2)
    gt_amp = torch.linalg.vector_norm(gt_disp, dim=2)

    moving = gt_amp >= torch.quantile(gt_amp.flatten(), 0.8)
    cosine = (pred_disp * gt_disp).sum(2) / (pred_amp * gt_amp).clamp_min(1e-12)
    direction_cosine = cosine[moving].mean() if moving.any() else cosine.new_tensor(0.0)
    top = gt_amp >= torch.quantile(gt_amp.flatten(), 0.9)

    gt_mean_amp = gt_amp.mean()
    metrics: dict[str, float | list[float]] = {
        "mean_epe": float(error.mean() * unit_scale),
        "rmse": float(torch.sqrt(error.square().mean()) * unit_scale),
        "final_epe": float(error[-1].mean() * unit_scale),
        "per_step_epe": [float(v * unit_scale) for v in error.mean(1)],
        "pred_mean_amplitude": float(pred_amp.mean() * unit_scale),
        "gt_mean_amplitude": float(gt_mean_amp * unit_scale),
        "amplitude_ratio": float(pred_amp.mean() / gt_mean_amp.clamp_min(1e-12)),
        "top10_amplitude_ratio": float(
            pred_amp[top].mean() / gt_amp[top].mean().clamp_min(1e-12)
        ),
        "moving_direction_cosine": float(direction_cosine),
    }
    return metrics


def evaluate_forecaster(
    forecaster: Forecaster,
    inputs: ForecastInputs,
    targets: ForecastTargets,
    *,
    unit_scale: float = 1000.0,
) -> dict[str, float | list[float]]:
    """调用预测器时只传 ForecastInputs，从 API 层隔离 future GT。"""

    if inputs.horizon != len(targets.future_states):
        raise ValueError("控制序列与 GT horizon 不一致")
    prediction = forecaster(inputs)
    return trajectory_metrics(prediction, inputs, targets, unit_scale=unit_scale)
