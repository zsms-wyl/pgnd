"""Map complete grasp1 actions to surface trajectories and reject bad GT.

An episode is a sliding window of the same recording.  This audit never
pretends windows are independent actions and never repairs a bad trajectory
with future observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import torch

from biomech.jaws import capsule_signed_distance

from .grasp1_actions import MotionAction
from .grasp1_geometry import CameraRobotCalibration, load_grasp1_jaw_pose


@dataclass(frozen=True)
class EpisodeWindow:
    path: Path
    start_frame: int
    stop_frame: int

    def covers(self, action: MotionAction) -> bool:
        return self.start_frame <= action.start_frame and action.end_frame < self.stop_frame


def list_episode_windows(root: str | Path) -> list[EpisodeWindow]:
    windows = []
    for path in sorted(Path(root).glob("episode_*")):
        # Explicitly exclude backup copies and diagnostic variants.
        if not re.fullmatch(r"episode_\d{4}", path.name):
            continue
        meta_path = path / "meta.txt"
        if not meta_path.exists() or not (path / "traj.npz").exists():
            continue
        meta = np.loadtxt(meta_path)
        if meta.shape != (3,) or meta[2] <= meta[1]:
            raise ValueError(f"invalid episode metadata: {meta_path}")
        windows.append(EpisodeWindow(path, int(meta[1]), int(meta[2])))
    return windows


def continuous_track_mask(
    trajectory: np.ndarray,
    *,
    max_step_m: float = 0.005,
    min_active_fraction: float = 0.5,
    min_net_m: float = 0.0001,
    max_net_m: float = 0.02,
) -> np.ndarray:
    """Retain particle identities with plausible continuous motion.

    Exact zero steps mostly mean stale/frozen tracking in these archived
    windows.  Large jumps are tracker swaps.  Both must fail the quality gate.
    """

    if trajectory.ndim != 3 or trajectory.shape[0] < 2 or trajectory.shape[2] != 3:
        raise ValueError("trajectory must be (T>=2, N, 3)")
    steps = np.linalg.norm(np.diff(trajectory, axis=0), axis=2)
    net = np.linalg.norm(trajectory[-1] - trajectory[0], axis=1)
    active = (steps > 1e-5).mean(axis=0)
    return (
        np.isfinite(trajectory).all(axis=(0, 2))
        & (steps.max(axis=0) < max_step_m)
        & (active > min_active_fraction)
        & (net > min_net_m)
        & (net < max_net_m)
    )


def audit_action_window(
    action: MotionAction,
    window: EpisodeWindow,
    robot_dir: str | Path,
    calibration: CameraRobotCalibration,
    *,
    min_tracks: int = 100,
    max_jaw_gap_m: float = 0.01,
) -> dict:
    if not window.covers(action):
        raise ValueError("episode does not cover complete action")
    with np.load(window.path / "traj.npz") as file:
        xyz = file["xyz"]
    start = action.start_frame - window.start_frame
    stop = action.end_frame - window.start_frame + 1
    if stop > len(xyz):
        raise ValueError("episode metadata exceeds saved trajectory")
    segment = xyz[start:stop]
    good = continuous_track_mask(segment)
    camera_indices_path = window.path / "cam_indices.txt"
    camera_indices_count = (
        len(np.atleast_1d(np.loadtxt(camera_indices_path)))
        if camera_indices_path.exists() else -1
    )
    identity_consistent = camera_indices_count == xyz.shape[1]

    pose = load_grasp1_jaw_pose(action.start_frame, robot_dir, calibration)
    tissue = torch.as_tensor(segment[0], dtype=torch.float64)
    signed, _, _ = capsule_signed_distance(tissue, pose)
    nearest = signed.min(0).values.detach().numpy()
    # The one-percent quantile resists a few mislabeled tool pixels.
    jaw_gap_p01_m = float(max(0, np.quantile(nearest, 0.01)))
    flags = []
    if not identity_consistent:
        flags.append("camera_indices_count_mismatch")
    if int(good.sum()) < min_tracks:
        flags.append("too_few_continuous_tracks")
    if jaw_gap_p01_m > max_jaw_gap_m:
        flags.append("jaw_surface_depth_mismatch")
    if calibration.fit_median_error_m > 0.005:
        flags.append("hand_eye_fit_error")
    return {
        "episode": window.path.name,
        "raw_frame_start": action.start_frame,
        "raw_frame_end": action.end_frame,
        "local_start": start,
        "local_stop_exclusive": stop,
        "n_points": int(xyz.shape[1]),
        "continuous_tracks": int(good.sum()),
        "continuous_track_fraction": float(good.mean()),
        "camera_indices_count": camera_indices_count,
        "jaw_surface_gap_p01_mm": jaw_gap_p01_m * 1000,
        "hand_eye_fit_median_mm": calibration.fit_median_error_m * 1000,
        "fit_ready": not flags,
        "quality_flags": flags,
    }


def build_action_manifest(
    actions: list[MotionAction],
    episodes_dir: str | Path,
    robot_dir: str | Path,
    calibration_path: str | Path,
) -> dict:
    calibration = CameraRobotCalibration.load(calibration_path)
    windows = list_episode_windows(episodes_dir)
    entries = []
    for action in actions:
        if not action.is_grasped:
            continue
        candidates = [
            audit_action_window(action, window, robot_dir, calibration)
            for window in windows if window.covers(action)
        ]
        candidates.sort(
            key=lambda c: (
                c["fit_ready"], c["continuous_tracks"], -c["jaw_surface_gap_p01_mm"]
            ), reverse=True,
        )
        entries.append({
            "action_id": action.action_id,
            "start_frame": action.start_frame,
            "end_frame": action.end_frame,
            "selected": candidates[0] if candidates else None,
            "candidates": candidates,
        })
    return {
        "protocol": "complete_actions_no_future_tissue_gt",
        "selection_rule": "prefer fit-ready, then continuous tracks, then nearest jaw surface",
        "fit_ready": len(entries) >= 4 and all(
            entry["selected"] is not None and entry["selected"]["fit_ready"]
            for entry in entries
        ),
        "actions": entries,
    }
