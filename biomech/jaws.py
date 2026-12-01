"""Two explicit jaw capsules and contacts defined in the robot pose frame.

All distances are metres.  ``DualJawPose.rotation`` maps local instrument axes
to the same world frame as the tissue mesh; no camera or robot calibration is
silently applied here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class JawGeometry:
    shaft_axis: int = 1
    opening_axis: int = 0
    length_m: float = 0.012
    radius_m: float = 0.0015
    closed_inner_gap_m: float = 0.001
    opening_span_m: float = 0.008

    def __post_init__(self) -> None:
        if self.shaft_axis not in range(3) or self.opening_axis not in range(3):
            raise ValueError("jaw axes must be 0, 1, or 2")
        if self.shaft_axis == self.opening_axis:
            raise ValueError("shaft and opening axes must differ")
        if self.length_m <= 0 or self.radius_m <= 0:
            raise ValueError("jaw length and radius must be positive")
        if self.closed_inner_gap_m < 0 or self.opening_span_m < 0:
            raise ValueError("jaw gaps must be nonnegative")


@dataclass(frozen=True)
class DualJawPose:
    tip: torch.Tensor
    rotation: torch.Tensor
    openness: float
    geometry: JawGeometry = JawGeometry()

    def __post_init__(self) -> None:
        if self.tip.shape != (3,) or self.rotation.shape != (3, 3):
            raise ValueError("tip and rotation must have shapes (3,) and (3, 3)")
        if not 0 <= self.openness <= 1:
            raise ValueError("openness must be in [0, 1]")
        if not torch.isfinite(self.tip).all() or not torch.isfinite(self.rotation).all():
            raise ValueError("jaw pose must be finite")
        eye = torch.eye(3, dtype=self.rotation.dtype, device=self.rotation.device)
        if not torch.allclose(self.rotation.T @ self.rotation, eye, atol=1e-3, rtol=0):
            raise ValueError("rotation must be orthonormal")
        if torch.linalg.det(self.rotation) < 0:
            raise ValueError("rotation must preserve orientation")

    @property
    def inner_gap_m(self) -> float:
        g = self.geometry
        return g.closed_inner_gap_m + self.openness * g.opening_span_m

    def segments(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return each capsule centreline's tip and rear endpoint, shape (2, 3)."""

        g = self.geometry
        lateral = self.rotation[:, g.opening_axis]
        shaft = self.rotation[:, g.shaft_axis]
        half_spacing = g.radius_m + self.inner_gap_m / 2
        starts = self.tip[None] + torch.stack((-lateral, lateral)) * half_spacing
        ends = starts + shaft[None] * g.length_m
        return starts, ends

    def world_from_jaw_local(self, jaw_ids: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        starts, _ = self.segments()
        return starts[jaw_ids] + local @ self.rotation.T


def capsule_signed_distance(
    points: torch.Tensor, pose: DualJawPose
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Signed surface distance, nearest centreline point, and outward normal.

    Each output has one row per jaw.  Positive distance means no penetration.
    """

    starts, ends = pose.segments()
    direction = ends - starts
    relative = points[None] - starts[:, None]
    projection = (relative * direction[:, None]).sum(-1) / direction.square().sum(-1)[:, None]
    projection = projection.clamp(0.0, 1.0)
    closest = starts[:, None] + projection[..., None] * direction[:, None]
    radial = points[None] - closest
    norm = torch.linalg.vector_norm(radial, dim=-1)
    # At the centreline the radial direction is undefined.  Use the inward
    # opening direction so collision still has a usable normal diagnostic.
    fallback = pose.rotation[:, pose.geometry.opening_axis]
    fallback = torch.stack((fallback, -fallback))[:, None]
    # Break the otherwise stationary exact-centreline case by one nanometre.
    radial = radial + (norm <= 1e-12)[..., None] * (1e-9 * fallback)
    norm = torch.linalg.vector_norm(radial, dim=-1)
    normal = radial / norm[..., None]
    return norm - pose.geometry.radius_m, closest, normal


@dataclass(frozen=True)
class JawAnchors:
    indices: torch.Tensor
    jaw_ids: torch.Tensor
    local_points: torch.Tensor
    local_normals: torch.Tensor

    def __post_init__(self) -> None:
        n = len(self.indices)
        if self.indices.shape != (n,) or self.jaw_ids.shape != (n,):
            raise ValueError("anchor indices and jaw ids must be one-dimensional")
        if self.local_points.shape != (n, 3) or self.local_normals.shape != (n, 3):
            raise ValueError("anchor local points and normals must be (C, 3)")
        if n and (int(self.jaw_ids.min()) < 0 or int(self.jaw_ids.max()) > 1):
            raise ValueError("jaw ids must be 0 or 1")


def capture_jaw_anchors(
    points: torch.Tensor,
    pose: DualJawPose,
    *,
    capture_margin_m: float = 0.002,
    eligible: torch.Tensor | None = None,
) -> JawAnchors:
    """Capture only currently observed vertices near a jaw surface.

    This must be called at the last observed frame, never on a future target.
    Empty anchors are a valid result and should be reported, not filled using
    future tissue positions.
    """

    if capture_margin_m < 0:
        raise ValueError("capture margin must be nonnegative")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    if eligible is not None and eligible.shape != (len(points),):
        raise ValueError("eligible must be (N,)")
    signed, _, normals = capsule_signed_distance(points, pose)
    nearest, jaw_ids = signed.min(0)
    selected = nearest <= capture_margin_m
    if eligible is not None:
        selected &= eligible.to(device=points.device, dtype=torch.bool)
    indices = selected.nonzero().flatten()
    jaw_ids = jaw_ids[indices]
    starts, _ = pose.segments()
    local_points = (points[indices] - starts[jaw_ids]) @ pose.rotation
    local_normals = normals[jaw_ids, indices] @ pose.rotation
    return JawAnchors(indices, jaw_ids, local_points, local_normals)


@dataclass(frozen=True)
class DualJawContact:
    pose: DualJawPose
    anchors: JawAnchors | None = None
    mode: Literal["free", "stick", "slip"] = "free"
    tangential_ratio: float = 0.05

    def __post_init__(self) -> None:
        if self.mode not in ("free", "stick", "slip"):
            raise ValueError("invalid jaw contact mode")
        if not 0 <= self.tangential_ratio <= 1:
            raise ValueError("tangential ratio must be in [0, 1]")

    def anchor_targets(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.anchors is None:
            empty = self.pose.tip.new_zeros((0, 3))
            return empty, empty
        a = self.anchors
        targets = self.pose.world_from_jaw_local(a.jaw_ids, a.local_points)
        normals = a.local_normals @ self.pose.rotation.T
        return targets, normals
