#!/usr/bin/env python3
"""只读检查 grasp5 表面序列能否进入新的生物力学链。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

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
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=120)
    parser.add_argument("--frame-step", type=int, default=3)
    parser.add_argument("--column-stride", type=int, default=32)
    parser.add_argument("--max-frame-jump-mm", type=float, default=5.0)
    args = parser.parse_args()

    sequence = load_grasp5_surface(
        args.surface,
        args.tool,
        start=args.start,
        stop=args.stop,
        frame_step=args.frame_step,
        column_stride=args.column_stride,
        max_frame_jump_m=args.max_frame_jump_mm / 1000.0,
    )
    displacement = torch.linalg.vector_norm(
        sequence.states - sequence.states[0:1], dim=2
    )
    tri = sequence.mesh.vertices[sequence.mesh.faces]
    edge_lengths = torch.cat(
        (
            torch.linalg.vector_norm(tri[:, 1] - tri[:, 0], dim=1),
            torch.linalg.vector_norm(tri[:, 2] - tri[:, 1], dim=1),
            torch.linalg.vector_norm(tri[:, 0] - tri[:, 2], dim=1),
        )
    )
    result = {
        "source": str(args.surface),
        "coordinate_system": "rectified_left_camera",
        "unit": "meter",
        "frames": len(sequence.states),
        "first_frame_id": int(sequence.frame_ids[0]),
        "last_frame_id": int(sequence.frame_ids[-1]),
        "vertices": len(sequence.mesh.vertices),
        "faces": len(sequence.mesh.faces),
        "observed_fraction": float(sequence.observed.float().mean()),
        "causally_rejected_fraction": float((~sequence.observed).float().mean()),
        "median_edge_mm": float(edge_lengths.median() * 1000),
        "p95_edge_mm": float(torch.quantile(edge_lengths, 0.95) * 1000),
        "mean_displacement_mm": float(displacement.mean() * 1000),
        "max_displacement_mm": float(displacement.max() * 1000),
        "warning": "该序列是一段连续操作，只用于接线和同场景系统辨识。",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
