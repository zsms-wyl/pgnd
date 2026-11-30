"""grasp1 机器人轨迹的动作级切分。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RobotTrajectory:
    frame_ids: np.ndarray
    positions_m: np.ndarray
    jaw: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.frame_ids)
        if self.positions_m.shape != (n, 3) or self.jaw.shape != (n,):
            raise ValueError("机器人轨迹形状不一致")


@dataclass(frozen=True)
class MotionAction:
    action_id: str
    start_index: int
    end_index: int
    start_frame: int
    end_frame: int
    duration_steps: int
    net_displacement_m: float
    path_length_m: float
    direction: tuple[float, float, float]
    closed_fraction: float

    @property
    def is_grasped(self) -> bool:
        return self.closed_fraction >= 0.5


def load_robot_trajectory(robot_dir: str | Path) -> RobotTrajectory:
    robot_dir = Path(robot_dir)
    files = sorted(robot_dir.glob("*.txt"))
    if len(files) < 2:
        raise ValueError(f"机器人轨迹文件不足: {robot_dir}")
    frame_ids, positions, jaw = [], [], []
    for path in files:
        value = np.loadtxt(path)
        if value.shape != (5, 3):
            raise ValueError(f"机器人文件形状应为 (5, 3): {path}")
        frame_ids.append(int(path.stem))
        positions.append(value[0])
        jaw.append(value[4, 0])
    return RobotTrajectory(
        np.asarray(frame_ids, dtype=np.int64),
        np.asarray(positions, dtype=np.float64),
        np.asarray(jaw, dtype=np.float64),
    )


def segment_motion_actions(
    trajectory: RobotTrajectory,
    *,
    step_threshold_m: float = 0.00005,
    min_duration_steps: int = 8,
    min_displacement_m: float = 0.001,
    closed_jaw_threshold: float = 0.3,
) -> list[MotionAction]:
    """把连续显著移动切成动作；阈值复现既有 grasp1 审计口径。"""

    if step_threshold_m <= 0 or min_duration_steps < 1 or min_displacement_m <= 0:
        raise ValueError("动作切分阈值必须为正")
    step = np.linalg.norm(np.diff(trajectory.positions_m, axis=0), axis=1)
    moving = step > step_threshold_m
    starts = np.flatnonzero(moving & np.r_[True, ~moving[:-1]])
    ends = np.flatnonzero(moving & np.r_[~moving[1:], True])

    actions = []
    for start, end_step in zip(starts, ends):
        duration = int(end_step - start + 1)
        if duration < min_duration_steps:
            continue
        end = int(end_step + 1)
        vector = trajectory.positions_m[end] - trajectory.positions_m[start]
        displacement = float(np.linalg.norm(vector))
        if displacement < min_displacement_m:
            continue
        path_length = float(step[start : end_step + 1].sum())
        direction = vector / max(displacement, 1e-12)
        closed_fraction = float(
            np.mean(trajectory.jaw[start : end + 1] < closed_jaw_threshold)
        )
        actions.append(
            MotionAction(
                action_id=f"action_{len(actions):03d}",
                start_index=int(start),
                end_index=end,
                start_frame=int(trajectory.frame_ids[start]),
                end_frame=int(trajectory.frame_ids[end]),
                duration_steps=duration,
                net_displacement_m=displacement,
                path_length_m=path_length,
                direction=tuple(float(v) for v in direction),
                closed_fraction=closed_fraction,
            )
        )
    return actions
