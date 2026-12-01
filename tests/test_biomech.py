from __future__ import annotations

import unittest

import torch

from biomech.contact import (
    ContactConfig,
    ContactObservation,
    ContactState,
    infer_contact_schedule,
)
from biomech.evaluation import (
    ActionSplit,
    ForecastInputs,
    ForecastTargets,
    evaluate_forecaster,
    leave_one_action_out,
    still_baseline,
)
from biomech.mesh import regular_grid_mesh
from biomech.jaws import (
    DualJawContact,
    DualJawPose,
    JawGeometry,
    capture_jaw_anchors,
    capsule_signed_distance,
)
from biomech.solver import KinematicContact, QuasiStaticShell, ShellParameters
from biomech.data.grasp1_actions import RobotTrajectory, segment_motion_actions
from biomech.data.grasp1_geometry import CameraRobotCalibration
from biomech.data.grasp1_manifest import continuous_track_mask


class MeshTest(unittest.TestCase):
    def test_regular_grid_counts_and_edges(self) -> None:
        mesh = regular_grid_mesh(4, 5, 0.01)
        self.assertEqual(mesh.vertices.shape, (20, 3))
        self.assertEqual(mesh.faces.shape, (24, 3))
        self.assertTrue(torch.all(mesh.edges[:, 0] < mesh.edges[:, 1]))
        self.assertGreater(len(mesh.hinges), 0)


class ContactStateTest(unittest.TestCase):
    def test_full_contact_cycle(self) -> None:
        obs = [
            ContactObservation(0.012, 1.0, 0.0),
            ContactObservation(0.007, 1.0, 0.0002),
            ContactObservation(0.007, 0.2, 0.0002),
            ContactObservation(0.007, 0.2, 0.0020),
            ContactObservation(0.009, 0.2, 0.0002),
            ContactObservation(0.009, 0.9, 0.0002),
            ContactObservation(0.011, 0.9, 0.0002),
        ]
        self.assertEqual(
            infer_contact_schedule(obs),
            [
                ContactState.FREE,
                ContactState.NEAR,
                ContactState.STICK,
                ContactState.SLIP,
                ContactState.STICK,
                ContactState.RELEASED,
                ContactState.FREE,
            ],
        )

    def test_distance_hysteresis(self) -> None:
        config = ContactConfig(enter_distance_m=0.008, leave_distance_m=0.010)
        states = infer_contact_schedule(
            [
                ContactObservation(0.007, 1.0, 0.0),
                ContactObservation(0.009, 1.0, 0.0),
                ContactObservation(0.011, 1.0, 0.0),
            ],
            config,
        )
        self.assertEqual(states, [ContactState.NEAR, ContactState.NEAR, ContactState.FREE])


class DualJawGeometryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = JawGeometry(
            length_m=0.01, radius_m=0.001, closed_inner_gap_m=0.002,
            opening_span_m=0.004,
        )
        self.tip = torch.zeros(3, dtype=torch.float64)
        self.rotation = torch.eye(3, dtype=torch.float64)

    def test_opening_changes_two_independent_capsules(self) -> None:
        closed = DualJawPose(self.tip, self.rotation, 0.0, self.geometry)
        opened = DualJawPose(self.tip, self.rotation, 1.0, self.geometry)
        c0, c1 = closed.segments()
        o0, o1 = opened.segments()
        self.assertTrue(torch.allclose(c0[:, 0], torch.tensor([-0.002, 0.002], dtype=torch.float64)))
        self.assertTrue(torch.allclose(o0[:, 0], torch.tensor([-0.004, 0.004], dtype=torch.float64)))
        self.assertTrue(torch.allclose(c1[:, 1], torch.tensor([0.01, 0.01], dtype=torch.float64)))
        self.assertTrue(torch.allclose(o1[:, 1], torch.tensor([0.01, 0.01], dtype=torch.float64)))

    def test_unilateral_distance_has_no_attraction_outside(self) -> None:
        pose = DualJawPose(self.tip, self.rotation, 0.0, self.geometry)
        points = torch.tensor([[0.0, 0.005, 0.0], [-0.0015, 0.005, 0.0]], dtype=torch.float64)
        signed, _, _ = capsule_signed_distance(points, pose)
        self.assertGreater(float(signed[:, 0].min()), 0.0)
        self.assertLess(float(signed[:, 1].min()), 0.0)

    def test_anchor_targets_follow_their_own_jaw(self) -> None:
        pose = DualJawPose(self.tip, self.rotation, 0.0, self.geometry)
        points = torch.tensor(
            [[-0.0015, 0.005, 0.0], [0.0015, 0.005, 0.0], [0.0, 0.03, 0.0]],
            dtype=torch.float64,
        )
        anchors = capture_jaw_anchors(points, pose, capture_margin_m=0.0005)
        self.assertEqual(anchors.indices.tolist(), [0, 1])
        self.assertEqual(anchors.jaw_ids.tolist(), [0, 1])
        moved = DualJawPose(
            torch.tensor([0.0, 0.001, 0.0], dtype=torch.float64),
            self.rotation, 1.0, self.geometry,
        )
        target, _ = DualJawContact(moved, anchors, "stick").anchor_targets()
        self.assertTrue(torch.allclose(target[:, 1], points[:2, 1] + 0.001))
        self.assertTrue(torch.allclose(target[:, 0], torch.tensor([-0.0035, 0.0035], dtype=torch.float64)))


class ActionSegmentationTest(unittest.TestCase):
    def test_segments_complete_actions_and_marks_grasp(self) -> None:
        import numpy as np

        position = np.zeros((40, 3), dtype=np.float64)
        position[3:14, 0] = np.linspace(0.0, 0.002, 11)
        position[14:24, 0] = 0.002
        position[24:36, 1] = np.linspace(0.0, 0.0022, 12)
        position[36:, 1] = 0.0022
        jaw = np.ones(40)
        jaw[24:36] = 0.0
        trajectory = RobotTrajectory(np.arange(40), position, jaw)
        actions = segment_motion_actions(trajectory)
        self.assertEqual(len(actions), 2)
        self.assertFalse(actions[0].is_grasped)
        self.assertTrue(actions[1].is_grasped)
        self.assertGreater(actions[1].net_displacement_m, 0.002)

    def test_quality_gate_rejects_frozen_and_swapped_tracks(self) -> None:
        import numpy as np

        trajectory = np.zeros((12, 3, 3), dtype=np.float64)
        trajectory[:, 0, 0] = np.linspace(0, 0.002, 12)
        trajectory[6:, 2, 0] = 0.2
        self.assertEqual(continuous_track_mask(trajectory).tolist(), [True, False, False])

    def test_robot_to_camera_transform_direction(self) -> None:
        import numpy as np

        calibration = CameraRobotCalibration(
            np.eye(3), np.array([1.0, 2.0, 3.0]), 0.0007
        )
        converted = calibration.robot_to_camera(np.array([[1.1, 2.2, 3.3]]))
        np.testing.assert_allclose(converted, [[0.1, 0.2, 0.3]])


class SolverTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_default_dtype(torch.float64)
        self.mesh = regular_grid_mesh(7, 7, 0.005)

    def test_rest_state_is_equilibrium(self) -> None:
        solver = QuasiStaticShell(self.mesh, ShellParameters())
        state, diag = solver.solve(max_iter=10)
        self.assertLess(float((state - self.mesh.vertices).abs().max()), 1e-12)
        self.assertLess(diag["total"], 1e-18)

    def test_dihedral_bending_responds_to_fold_but_not_translation(self) -> None:
        solver = QuasiStaticShell(
            self.mesh,
            ShellParameters(membrane=0, attachment=0, contact=0, bending=1),
        )
        translated = self.mesh.vertices + torch.tensor([0.01, -0.02, 0.03])
        flat_energy = solver.energy_terms(translated)["bending"]
        bent = self.mesh.vertices.clone()
        bent[len(bent) // 2, 2] += 0.002
        bend_energy = solver.energy_terms(bent)["bending"]
        self.assertLess(float(flat_energy), 1e-20)
        self.assertGreater(float(bend_energy), 1e-6)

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

    def test_slip_weakens_tangential_contact(self) -> None:
        radius = torch.linalg.vector_norm(self.mesh.vertices[:, :2], dim=1)
        contact_idx = torch.where(radius < 0.006)[0]
        target = self.mesh.vertices[contact_idx] + torch.tensor([0.004, 0.0, 0.0])
        normals = self.mesh.vertex_normals[contact_idx]
        solver = QuasiStaticShell(
            self.mesh,
            ShellParameters(attachment=0.03, contact=400.0),
        )
        stick, _ = solver.solve(KinematicContact(contact_idx, target), max_iter=80)
        slip, _ = solver.solve(
            KinematicContact(
                contact_idx,
                target,
                mode="slip",
                normals=normals,
                tangential_ratio=0.01,
            ),
            max_iter=80,
        )
        stick_x = (stick[contact_idx, 0] - self.mesh.vertices[contact_idx, 0]).abs().mean()
        slip_x = (slip[contact_idx, 0] - self.mesh.vertices[contact_idx, 0]).abs().mean()
        self.assertLess(float(slip_x), float(stick_x))

    def test_dual_jaw_collision_pushes_outward_only(self) -> None:
        mesh = regular_grid_mesh(11, 11, 0.001)
        solver = QuasiStaticShell(mesh, ShellParameters(contact=400.0))
        geometry = JawGeometry(length_m=0.01, radius_m=0.0015, opening_span_m=0.002)
        pose = DualJawPose(
            torch.tensor([0.0, 0.0, 0.0004]),
            torch.eye(3), 1.0, geometry,
        )
        state = mesh.vertices.clone().requires_grad_(True)
        collision = solver.energy_terms(state, DualJawContact(pose))["collision"]
        collision.backward()
        near_left = torch.where(
            (mesh.vertices[:, 0] == -0.002) & (mesh.vertices[:, 1] == 0)
        )[0].item()
        far = torch.where(
            (mesh.vertices[:, 0] == 0.005) & (mesh.vertices[:, 1] == 0.005)
        )[0].item()
        self.assertLess(float(state.grad[near_left, 0]), 0.0)
        self.assertEqual(float(state.grad[far].abs().sum()), 0.0)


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
