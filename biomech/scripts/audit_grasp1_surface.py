#!/usr/bin/env python3
"""Save an action-to-surface manifest with explicit 3D quality gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from biomech.data.grasp1_actions import load_robot_trajectory, segment_motion_actions
from biomech.data.grasp1_manifest import build_action_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-dir", type=Path, required=True)
    parser.add_argument("--episodes-dir", type=Path, required=True)
    parser.add_argument("--hand-eye", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trajectory = load_robot_trajectory(args.robot_dir)
    actions = segment_motion_actions(trajectory)
    manifest = build_action_manifest(actions, args.episodes_dir, args.robot_dir, args.hand_eye)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "fit_ready": manifest["fit_ready"],
        "actions": [
            {"id": entry["action_id"], "selected": entry["selected"]}
            for entry in manifest["actions"]
        ],
        "saved": str(args.out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
