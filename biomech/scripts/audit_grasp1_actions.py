#!/usr/bin/env python3
"""盘点 grasp1 动作，并生成夹持内 leave-one-action-out 切分。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from biomech.data import load_robot_trajectory, segment_motion_actions
from biomech.evaluation import leave_one_action_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robot-dir",
        type=Path,
        default=Path("experiments/log/data/grasp1_processed/episode_0000/robot"),
    )
    args = parser.parse_args()

    trajectory = load_robot_trajectory(args.robot_dir)
    actions = segment_motion_actions(trajectory)
    grasped = [action for action in actions if action.is_grasped]
    folds = leave_one_action_out([action.action_id for action in grasped])
    result = {
        "robot_frames": len(trajectory.frame_ids),
        "actions": len(actions),
        "grasped_actions": len(grasped),
        "grasped_action_details": [
            {
                "action_id": action.action_id,
                "start_frame": action.start_frame,
                "end_frame": action.end_frame,
                "duration_steps": action.duration_steps,
                "net_displacement_mm": action.net_displacement_m * 1000,
                "path_length_mm": action.path_length_m * 1000,
                "direction": action.direction,
                "closed_fraction": action.closed_fraction,
            }
            for action in grasped
        ],
        "leave_one_action_out": [
            {
                "train": list(fold.train_actions),
                "test": list(fold.test_actions),
            }
            for fold in folds
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
