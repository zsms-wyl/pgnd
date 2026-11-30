#!/usr/bin/env python3
"""grasp5 上的无调参、无未来 GT 物理预测 smoke test。

该脚本只验证真实数据接口是否闭环。接触采用“首次进入半径后完全粘连”，参数没有拟合，
因此数值不能作为最终模型成绩。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from biomech.contact import (
    ContactObservation,
    ContactState,
    ContactStateMachine,
    infer_contact_schedule,
)
from biomech.data import load_grasp5_surface
from biomech.evaluation import (
    ForecastInputs,
    ForecastTargets,
    evaluate_forecaster,
    still_baseline,
)
from biomech.mesh import SurfaceMesh
from biomech.solver import KinematicContact, QuasiStaticShell, ShellParameters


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
    parser.add_argument("--jaw", type=Path, default=Path("_scratch/jaw_seq.npz"))
    parser.add_argument("--contact-radius-mm", type=float, default=8.0)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("/tmp/grasp5_biomech_pilot.json"))
    args = parser.parse_args()

    sequence = load_grasp5_surface(
        args.surface,
        args.tool,
        start=args.start,
        stop=args.stop,
        frame_step=args.frame_step,
        column_stride=args.column_stride,
    )
    tips = sequence.tool_features[:, :3]
    nearest = torch.cdist(tips[:, None], sequence.states).squeeze(1).min(1).values
    step = torch.zeros_like(nearest)
    step[1:] = torch.linalg.vector_norm(tips[1:] - tips[:-1], dim=1)
    jaw = np.load(args.jaw)["jaw_rad"]
    raw_frames = sequence.frame_ids.numpy()
    openness = np.clip((jaw[raw_frames] + 0.1) / 1.1, 0.0, 1.0)
    observed_schedule = infer_contact_schedule(
        [
            ContactObservation(float(d), float(o), float(v))
            for d, o, v in zip(nearest, openness, step)
        ]
    )
    candidates = torch.tensor(
        [i for i, state in enumerate(observed_schedule) if state is ContactState.STICK]
    )
    candidates = candidates[candidates >= 1]
    if not len(candidates):
        raise SystemExit("没有检测到接触；请检查坐标系或增大 --contact-radius-mm")
    contact_t = int(candidates[0])
    horizon = min(args.horizon, len(sequence.states) - contact_t - 1)
    if horizon < 1:
        raise SystemExit("接触帧之后没有足够的预测帧")

    contact_distance = torch.linalg.vector_norm(
        sequence.states[contact_t] - tips[contact_t], dim=1
    )
    contact_indices = torch.where(contact_distance <= args.contact_radius_mm / 1000.0)[0]
    if not len(contact_indices):
        raise SystemExit("接触区域为空")

    # 预测起点是当前观测状态；把它作为该 rollout 的应力自由参考，而不是序列首帧。
    pilot_mesh = SurfaceMesh(sequence.states[contact_t], sequence.mesh.faces)
    xy = pilot_mesh.vertices[:, :2]
    radial = torch.linalg.vector_norm(xy - tips[contact_t, :2], dim=1)
    radial = radial / radial.max().clamp_min(1e-12)
    attachment_weights = 0.2 + 0.8 * radial.square()
    solver = QuasiStaticShell(
        pilot_mesh,
        ShellParameters(membrane=1.0, bending=0.04, attachment=0.03, contact=400.0),
        attachment_weights,
    )

    base_contact = sequence.states[contact_t, contact_indices]
    future_tip_delta = tips[contact_t + 1 : contact_t + 1 + horizon] - tips[contact_t]
    contact_targets = base_contact[None] + future_tip_delta[:, None]
    future_machine = ContactStateMachine(initial_state=ContactState.STICK)
    future_states = []
    for t in range(contact_t + 1, contact_t + 1 + horizon):
        future_states.append(
            future_machine.update(
                ContactObservation(
                    float(nearest[contact_t]), float(openness[t]), float(step[t])
                )
            )
        )
    history = sequence.states[contact_t - 1 : contact_t + 1]
    inputs = ForecastInputs(history, {"contact_targets": contact_targets})
    valid_target = sequence.observed[
        contact_t + 1 : contact_t + 1 + horizon
    ].all(0)
    targets = ForecastTargets(
        sequence.states[contact_t + 1 : contact_t + 1 + horizon], valid_target
    )

    saved_prediction: list[torch.Tensor] = []

    def physics_forecaster(public_inputs: ForecastInputs) -> torch.Tensor:
        state = public_inputs.history[-1]
        states = []
        normals = pilot_mesh.vertex_normals[contact_indices]
        for target, contact_state in zip(
            public_inputs.future_controls["contact_targets"], future_states
        ):
            contact = None
            if contact_state in (ContactState.STICK, ContactState.SLIP):
                contact = KinematicContact(
                    contact_indices,
                    target,
                    mode="slip" if contact_state is ContactState.SLIP else "stick",
                    normals=normals if contact_state is ContactState.SLIP else None,
                )
            state, _ = solver.solve(contact, initial=state, max_iter=args.max_iter)
            states.append(state)
        prediction = torch.stack(states)
        saved_prediction[:] = [prediction]
        return prediction

    physics_metrics = evaluate_forecaster(physics_forecaster, inputs, targets)
    prediction = saved_prediction[0]
    result = {
        "status": "unfitted_real_data_smoke_test",
        "protocol": "forecast_no_future_tissue_gt",
        "unit": "mm",
        "contact_time_index": contact_t,
        "contact_frame_id": int(sequence.frame_ids[contact_t]),
        "contact_radius_mm": args.contact_radius_mm,
        "n_contact_vertices": len(contact_indices),
        "n_evaluated_vertices": int(valid_target.sum()),
        "horizon": horizon,
        "future_contact_states": [state.value for state in future_states],
        "still": evaluate_forecaster(still_baseline, inputs, targets),
        "physics": physics_metrics,
        "final_flipped_face_fraction": solver.flipped_face_fraction(prediction[-1]),
        "limitations": [
            "物理参数尚未辨识",
            "已有 stick/slip/released 状态，但尚无双夹爪几何和库仑摩擦",
            "grasp5 是单段连续操作，不能评价跨操作泛化",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
