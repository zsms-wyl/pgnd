"""Align grasp1 robot gripper poses to camera-0 tissue coordinates.

The saved hand-eye fit maps camera coordinates to robot coordinates.  Its
instrument tip was fitted from the visible tool mask; the jaw capsule size is
still a configurable approximation, not a CAD measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from biomech.jaws import DualJawPose, JawGeometry


@dataclass(frozen=True)
class CameraRobotCalibration:
    camera_to_robot_rotation: np.ndarray
    camera_to_robot_translation_m: np.ndarray
    fit_median_error_m: float

    def __post_init__(self) -> None:
        r = self.camera_to_robot_rotation
        t = self.camera_to_robot_translation_m
        if r.shape != (3, 3) or t.shape != (3,):
            raise ValueError("hand-eye R and t must be (3, 3) and (3,)")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-3):
            raise ValueError("hand-eye rotation is not orthonormal")
        if np.linalg.det(r) < 0 or not np.isfinite(t).all():
            raise ValueError("invalid hand-eye transform")

    @classmethod
    def load(cls, path: str | Path) -> CameraRobotCalibration:
        with np.load(path) as file:
            r = np.asarray(file["R"], dtype=np.float64)
            t = np.asarray(file["t"], dtype=np.float64)
            residual = np.asarray(file["res"], dtype=np.float64)
        # The stored fit residual is in millimetres.
        return cls(r, t, float(np.median(residual)) / 1000.0)

    def robot_to_camera(self, points_m: np.ndarray) -> np.ndarray:
        return (np.asarray(points_m) - self.camera_to_robot_translation_m) @ self.camera_to_robot_rotation

    def jaw_pose_from_record(
        self,
        robot_record: np.ndarray,
        geometry: JawGeometry = JawGeometry(),
    ) -> DualJawPose:
        if robot_record.shape != (5, 3):
            raise ValueError("grasp1 robot record must be (5, 3)")
        tip_camera = self.robot_to_camera(robot_record[0])
        rotation_camera = self.camera_to_robot_rotation.T @ robot_record[1:4]
        jaw = float(robot_record[4, 0])
        openness = float(np.clip((jaw + 0.1) / 1.1, 0.0, 1.0))
        return DualJawPose(
            torch.as_tensor(tip_camera, dtype=torch.float64),
            torch.as_tensor(rotation_camera, dtype=torch.float64),
            openness,
            geometry,
        )


def load_grasp1_jaw_pose(
    frame_id: int,
    robot_dir: str | Path,
    calibration: CameraRobotCalibration,
    geometry: JawGeometry = JawGeometry(),
) -> DualJawPose:
    path = Path(robot_dir) / f"{frame_id:06d}.txt"
    return calibration.jaw_pose_from_record(np.loadtxt(path), geometry)
