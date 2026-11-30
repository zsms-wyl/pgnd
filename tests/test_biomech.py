from __future__ import annotations

import unittest

import torch

from biomech.evaluation import (
    ActionSplit,
    ForecastInputs,
    ForecastTargets,
    evaluate_forecaster,
    leave_one_action_out,
    still_baseline,
)
from biomech.mesh import regular_grid_mesh
from biomech.solver import KinematicContact, QuasiStaticShell, ShellParameters


class MeshTest(unittest.TestCase):
    def test_regular_grid_counts_and_edges(self) -> None:
        mesh = regular_grid_mesh(4, 5, 0.01)
        self.assertEqual(mesh.vertices.shape, (20, 3))
        self.assertEqual(mesh.faces.shape, (24, 3))
        self.assertTrue(torch.all(mesh.edges[:, 0] < mesh.edges[:, 1]))


class SolverTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_default_dtype(torch.float64)
        self.mesh = regular_grid_mesh(7, 7, 0.005)

    def test_rest_state_is_equilibrium(self) -> None:
        solver = QuasiStaticShell(self.mesh, ShellParameters())
        state, diag = solver.solve(max_iter=10)
        self.assertLess(float((state - self.mesh.vertices).abs().max()), 1e-12)
        self.assertLess(diag["total"], 1e-18)

    def test_grasp_moves_center_and_preserves_orientation(self) -> None:
        radius = torch.linalg.vector_norm(self.mesh.vertices[:, :2], dim=1)
        contact_idx = torch.where(radius < 0.006)[0]
        target = self.mesh.vertices[contact_idx] + torch.tensor([0.001, 0.0, 0.004])
        solver = QuasiStaticShell(
            self.mesh,
            ShellParameters(membrane=1.0, bending=0.04, attachment=0.03, contact=400.0),
        )
        state, _ = solver.solve(KinematicContact(contact_idx, target), max_iter=80)
        center_lift = float((state[contact_idx, 2] - self.mesh.vertices[contact_idx, 2]).mean())
        outer = radius > 0.018
        outer_lift = float((state[outer, 2] - self.mesh.vertices[outer, 2]).abs().mean())
        self.assertGreater(center_lift, 0.003)
        self.assertLess(outer_lift, center_lift)
        self.assertEqual(solver.flipped_face_fraction(state), 0.0)

    def test_stronger_attachment_reduces_far_field_motion(self) -> None:
        radius = torch.linalg.vector_norm(self.mesh.vertices[:, :2], dim=1)
        contact_idx = torch.where(radius < 0.006)[0]
        target = self.mesh.vertices[contact_idx] + torch.tensor([0.0, 0.0, 0.004])
        weak = QuasiStaticShell(
            self.mesh,
            ShellParameters(attachment=0.005, contact=400.0),
        )
        strong = QuasiStaticShell(
            self.mesh,
            ShellParameters(attachment=0.2, contact=400.0),
        )
        weak_state, _ = weak.solve(KinematicContact(contact_idx, target), max_iter=80)
        strong_state, _ = strong.solve(KinematicContact(contact_idx, target), max_iter=80)
        far = radius > 0.012
        weak_motion = torch.linalg.vector_norm(
            weak_state[far] - self.mesh.vertices[far], dim=1
        ).mean()
        strong_motion = torch.linalg.vector_norm(
            strong_state[far] - self.mesh.vertices[far], dim=1
        ).mean()
        self.assertLess(float(strong_motion), float(weak_motion))


class EvaluationTest(unittest.TestCase):
    def test_forecaster_receives_no_target(self) -> None:
        history = torch.zeros((2, 3, 3), dtype=torch.float64)
        inputs = ForecastInputs(history, {"tool": torch.ones((4, 3))})
        targets = ForecastTargets(torch.zeros((4, 3, 3), dtype=torch.float64))
        seen = []

        def spy(public_inputs: ForecastInputs) -> torch.Tensor:
            seen.append(tuple(public_inputs.__dataclass_fields__))
            return still_baseline(public_inputs)

        metrics = evaluate_forecaster(spy, inputs, targets)
        self.assertEqual(seen, [("history", "future_controls")])
        self.assertEqual(metrics["mean_epe"], 0.0)

    def test_action_split_rejects_leakage(self) -> None:
        with self.assertRaises(ValueError):
            ActionSplit(("pull_1", "pull_2"), ("pull_2",))
        folds = leave_one_action_out(["pull_1", "pull_2", "pull_3", "pull_4"])
        self.assertEqual(len(folds), 4)
        self.assertTrue(all(len(fold.test_actions) == 1 for fold in folds))


if __name__ == "__main__":
    unittest.main()
