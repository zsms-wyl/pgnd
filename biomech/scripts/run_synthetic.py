#!/usr/bin/env python3
"""合成牵拉 smoke test：验证求解器、无泄漏协议和三类基线。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from biomech.evaluation import (
    ForecastInputs,
    ForecastTargets,
    constant_velocity_baseline,
    evaluate_forecaster,
    still_baseline,
)
from biomech.mesh import regular_grid_mesh
from biomech.solver import KinematicContact, QuasiStaticShell, ShellParameters


def radial_attachment(vertices: torch.Tensor) -> torch.Tensor:
    radius = torch.linalg.vector_norm(vertices[:, :2], dim=1)
    radius = radius / radius.max().clamp_min(1e-12)
    return 0.15 + 0.85 * radius.square()


def rollout(
    solver: QuasiStaticShell,
    contact_indices: torch.Tensor,
    targets: torch.Tensor,
    initial: torch.Tensor,
    max_iter: int,
) -> torch.Tensor:
    states = []
    state = initial
    for target in targets:
        state, _ = solver.solve(
            KinematicContact(contact_indices, target), initial=state, max_iter=max_iter
        )
        states.append(state)
    return torch.stack(states)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/tmp/biomech_synthetic.json"))
    parser.add_argument("--max-iter", type=int, default=70)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    mesh = regular_grid_mesh(13, 13, spacing=0.004)
    radius = torch.linalg.vector_norm(mesh.vertices[:, :2], dim=1)
    contact_indices = torch.where(radius <= 0.0081)[0]

    truth_solver = QuasiStaticShell(
        mesh,
        ShellParameters(membrane=1.0, bending=0.04, attachment=0.025, contact=400.0),
        radial_attachment(mesh.vertices),
    )
    model_solver = QuasiStaticShell(
        mesh,
        ShellParameters(membrane=1.0, bending=0.035, attachment=0.03, contact=350.0),
        radial_attachment(mesh.vertices),
    )

    horizon = 6
    alpha = torch.linspace(1 / horizon, 1.0, horizon)
    tool_displacement = torch.stack(
        (0.002 * alpha, torch.zeros_like(alpha), 0.006 * alpha), dim=1
    )
    contact_targets = mesh.vertices[contact_indices][None] + tool_displacement[:, None]
    gt = rollout(truth_solver, contact_indices, contact_targets, mesh.vertices, args.max_iter)

    # 两帧静止历史，确保恒速基线不会偷看未来运动。
    history = torch.stack((mesh.vertices, mesh.vertices))
    inputs = ForecastInputs(history, {"contact_targets": contact_targets})
    targets = ForecastTargets(gt)

    def physics_forecaster(public_inputs: ForecastInputs) -> torch.Tensor:
        return rollout(
            model_solver,
            contact_indices,
            public_inputs.future_controls["contact_targets"],
            public_inputs.history[-1],
            args.max_iter,
        )

    result = {
        "protocol": "forecast_no_future_gt",
        "unit": "mm",
        "n_vertices": len(mesh.vertices),
        "n_faces": len(mesh.faces),
        "n_contact": len(contact_indices),
        "still": evaluate_forecaster(still_baseline, inputs, targets),
        "constant_velocity": evaluate_forecaster(
            constant_velocity_baseline, inputs, targets
        ),
        "physics": evaluate_forecaster(physics_forecaster, inputs, targets),
        "physics_flipped_face_fraction_final": model_solver.flipped_face_fraction(
            physics_forecaster(inputs)[-1]
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
