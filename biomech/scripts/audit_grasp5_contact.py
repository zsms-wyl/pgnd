#!/usr/bin/env python3
"""使用原始 jaw 序列审计 grasp5 的接触状态；不使用已知错误的 tool_feat 开合列。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from biomech.contact import ContactConfig, ContactObservation, infer_contact_schedule
from biomech.data import load_grasp5_surface


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--surface",
        type=Path,
        default=Path("experiments/log/mvp/grasp5_seq/fusion_track_v4/surf_columns.npz"),
    )
    parser.add_argument(
        "--tool",
        type=Path,
        default=Path("experiments/log/data/grasp5_processed/tool_feat_seq.npz"),
    )
    parser.add_argument("--jaw", type=Path, default=Path("_scratch/jaw_seq.npz"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=825)
    parser.add_argument("--frame-step", type=int, default=3)
    parser.add_argument("--column-stride", type=int, default=16)
    args = parser.parse_args()

    sequence = load_grasp5_surface(
        args.surface,
        args.tool,
        start=args.start,
        stop=args.stop,
        frame_step=args.frame_step,
        column_stride=args.column_stride,
        min_valid_fraction=0.8,
    )
    jaw = np.load(args.jaw)["jaw_rad"]
    raw_frames = sequence.frame_ids.numpy()
    if int(raw_frames.max()) >= len(jaw):
        raise SystemExit("jaw 序列短于所选视频帧")
    openness = np.clip((jaw[raw_frames] + 0.1) / 1.1, 0.0, 1.0)

    tips = sequence.tool_features[:, :3]
    distance = torch.cdist(tips[:, None], sequence.states).squeeze(1).min(1).values
    step = torch.zeros_like(distance)
    step[1:] = torch.linalg.vector_norm(tips[1:] - tips[:-1], dim=1)
    observations = [
        ContactObservation(float(d), float(o), float(v))
        for d, o, v in zip(distance, openness, step)
    ]
    schedule = infer_contact_schedule(observations, ContactConfig())
    transitions = []
    previous = None
    for i, state in enumerate(schedule):
        if state != previous:
            transitions.append(
                {
                    "time_index": i,
                    "frame_id": int(sequence.frame_ids[i]),
                    "state": state.value,
                    "distance_mm": float(distance[i] * 1000),
                    "openness": float(openness[i]),
                    "tool_step_mm": float(step[i] * 1000),
                }
            )
            previous = state

    legacy = sequence.tool_features[:, 6].numpy()
    result = {
        "frames": len(schedule),
        "state_counts": dict(Counter(state.value for state in schedule)),
        "transitions": transitions,
        "legacy_tool_feat_openness_mae": float(np.mean(np.abs(legacy - openness))),
        "legacy_warning": "tool_feat 第 7 列与原始 jaw 开合不同步，接触判定不得使用它。",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
