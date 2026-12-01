"""准静态表面组织求解器。

这是第一阶段的可验证物理核心：膜拉伸、弯曲平滑、软附着和粘连接触。
它暂时不包含惯性、完整的双侧单边接触或库仑摩擦。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import torch

from .mesh import SurfaceMesh
from .jaws import DualJawContact, capsule_signed_distance


@dataclass(frozen=True)
class ShellParameters:
    membrane: float = 1.0
    bending: float = 0.02
    attachment: float = 0.02
    contact: float = 200.0
    collision: float = 2000.0
    bending_mode: Literal["dihedral", "laplacian"] = "dihedral"

    def __post_init__(self) -> None:
        for name in ("membrane", "bending", "attachment", "contact", "collision"):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} 必须非负")
        if self.bending_mode not in ("dihedral", "laplacian"):
            raise ValueError("bending_mode 必须是 dihedral 或 laplacian")


def dihedral_angles(vertices: torch.Tensor, hinges: torch.Tensor) -> torch.Tensor:
    """Signed angle between neighboring faces, in radians."""

    if not len(hinges):
        return vertices.new_zeros((0,))
    a, b, c, d = vertices[hinges].unbind(1)
    edge = b - a
    first = torch.cross(edge, c - a, dim=1)
    second = torch.cross(-edge, d - b, dim=1)
    first = first / torch.linalg.vector_norm(first, dim=1, keepdim=True).clamp_min(1e-12)
    second = second / torch.linalg.vector_norm(second, dim=1, keepdim=True).clamp_min(1e-12)
    edge = edge / torch.linalg.vector_norm(edge, dim=1, keepdim=True).clamp_min(1e-12)
    cosine = (first * second).sum(1)
    sine = (torch.cross(first, second, dim=1) * edge).sum(1)
    return torch.atan2(sine, cosine)


@dataclass(frozen=True)
class KinematicContact:
    """高摩擦粘连状态下的接触目标。

    indices 是当前被夹持的表面顶点，targets 是器械运动给出的目标位置。
    weights 可表达接触置信度或接触区域边缘的软过渡。
    """

    indices: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor | None = None
    mode: Literal["stick", "slip"] = "stick"
    normals: torch.Tensor | None = None
    tangential_ratio: float = 0.05

    def validate(self, n_vertices: int) -> None:
        if self.indices.ndim != 1:
            raise ValueError("contact indices 必须是一维")
        if self.targets.shape != (len(self.indices), 3):
            raise ValueError("contact targets 必须是 (C, 3)")
        if self.indices.numel() and (
            int(self.indices.min()) < 0 or int(self.indices.max()) >= n_vertices
        ):
            raise ValueError("contact indices 越界")
        if self.weights is not None and self.weights.shape != (len(self.indices),):
            raise ValueError("contact weights 必须是 (C,)")
        if self.mode not in ("stick", "slip"):
            raise ValueError("contact mode 必须是 stick 或 slip")
        if not 0 <= self.tangential_ratio <= 1:
            raise ValueError("tangential_ratio 必须在 [0, 1]")
        if self.mode == "slip":
            if self.normals is None or self.normals.shape != (len(self.indices), 3):
                raise ValueError("slip 接触必须提供 (C, 3) normals")


class QuasiStaticShell:
    """通过最小化势能求每一帧平衡状态。"""

    def __init__(
        self,
        mesh: SurfaceMesh,
        parameters: ShellParameters,
        attachment_weights: torch.Tensor | None = None,
    ) -> None:
        self.mesh = mesh
        self.parameters = parameters
        self.x0 = mesh.vertices
        self.edges = mesh.edges
        self.hinges = mesh.hinges
        self.rest_dihedral = dihedral_angles(self.x0, self.hinges)
        i, j = self.edges.unbind(1)
        self.rest_lengths = torch.linalg.vector_norm(self.x0[i] - self.x0[j], dim=1)
        if torch.any(self.rest_lengths <= 0):
            raise ValueError("网格包含零长度边")

        if attachment_weights is None:
            attachment_weights = torch.ones(
                len(self.x0), dtype=self.x0.dtype, device=self.x0.device
            )
        attachment_weights = torch.as_tensor(
            attachment_weights, dtype=self.x0.dtype, device=self.x0.device
        )
        if attachment_weights.shape != (len(self.x0),):
            raise ValueError("attachment_weights 必须是 (N,)")
        if torch.any(attachment_weights < 0):
            raise ValueError("attachment_weights 必须非负")
        self.attachment_weights = attachment_weights

        degree = torch.zeros(len(self.x0), dtype=self.x0.dtype, device=self.x0.device)
        degree.index_add_(0, i, torch.ones_like(i, dtype=self.x0.dtype))
        degree.index_add_(0, j, torch.ones_like(j, dtype=self.x0.dtype))
        self.degree = degree.clamp_min(1)

    def energy_terms(
        self, x: torch.Tensor, contact: KinematicContact | DualJawContact | None = None
    ) -> Mapping[str, torch.Tensor]:
        """返回各能量项；所有项都按元素数归一化，便于跨网格调参。"""

        if x.shape != self.x0.shape:
            raise ValueError("x 必须与静息网格同形")
        p = self.parameters
        i, j = self.edges.unbind(1)

        lengths = torch.linalg.vector_norm(x[i] - x[j], dim=1)
        relative_stretch = (lengths - self.rest_lengths) / self.rest_lengths
        membrane = 0.5 * p.membrane * relative_stretch.square().mean()

        u = x - self.x0
        if p.bending_mode == "dihedral":
            angles = dihedral_angles(x, self.hinges)
            delta = angles - self.rest_dihedral
            wrapped = torch.atan2(torch.sin(delta), torch.cos(delta))
            bending = (
                0.5 * p.bending * wrapped.square().mean()
                if len(wrapped) else x.new_zeros(())
            )
        else:
            # Historical surrogate for ablation against the physical hinge term.
            neighbour_sum = torch.zeros_like(u)
            neighbour_sum.index_add_(0, i, u[j])
            neighbour_sum.index_add_(0, j, u[i])
            lap_u = u - neighbour_sum / self.degree[:, None]
            bending = 0.5 * p.bending * lap_u.square().sum(1).mean()

        attachment = (
            0.5
            * p.attachment
            * (self.attachment_weights * u.square().sum(1)).mean()
        )

        contact_energy = x.new_zeros(())
        collision_energy = x.new_zeros(())
        if isinstance(contact, DualJawContact):
            # Two unilateral capsule constraints: vertices outside either jaw
            # receive exactly zero collision energy.  No tissue GT enters here.
            signed, _, _ = capsule_signed_distance(x, contact.pose)
            penetration = torch.relu(-signed)
            rest_signed, _, _ = capsule_signed_distance(self.x0, contact.pose)
            support = int((rest_signed <= 2 * contact.pose.geometry.radius_m).sum())
            collision_energy = (
                0.5 * p.collision * penetration.square().sum() / max(support, 1)
            )
            if contact.mode != "free" and contact.anchors is not None:
                anchors = contact.anchors
                idx = anchors.indices.to(device=x.device, dtype=torch.long)
                if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= len(x)):
                    raise ValueError("jaw anchor indices out of range")
                if len(idx):
                    targets, normals = contact.anchor_targets()
                    targets = targets.to(device=x.device, dtype=x.dtype)
                    normals = normals.to(device=x.device, dtype=x.dtype)
                    residual = x[idx] - targets
                    if contact.mode == "slip":
                        normals = normals / torch.linalg.vector_norm(
                            normals, dim=1, keepdim=True
                        ).clamp_min(1e-12)
                        normal_residual = (residual * normals).sum(1, keepdim=True) * normals
                        tangent_residual = residual - normal_residual
                        residual2 = normal_residual.square().sum(1)
                        residual2 += contact.tangential_ratio * tangent_residual.square().sum(1)
                    else:
                        residual2 = residual.square().sum(1)
                    contact_energy = 0.5 * p.contact * residual2.mean()
        elif contact is not None and len(contact.indices):
            contact.validate(len(x))
            idx = contact.indices.to(device=x.device, dtype=torch.long)
            targets = contact.targets.to(device=x.device, dtype=x.dtype)
            residual = x[idx] - targets
            if contact.mode == "slip":
                normals = contact.normals.to(device=x.device, dtype=x.dtype)
                normals = normals / torch.linalg.vector_norm(
                    normals, dim=1, keepdim=True
                ).clamp_min(1e-12)
                normal_residual = (residual * normals).sum(1, keepdim=True) * normals
                tangent_residual = residual - normal_residual
                residual2 = normal_residual.square().sum(1)
                residual2 = residual2 + contact.tangential_ratio * tangent_residual.square().sum(1)
            else:
                residual2 = residual.square().sum(1)
            if contact.weights is not None:
                weights = contact.weights.to(device=x.device, dtype=x.dtype)
                residual2 = residual2 * weights
            contact_energy = 0.5 * p.contact * residual2.mean()

        return {
            "membrane": membrane,
            "bending": bending,
            "attachment": attachment,
            "contact": contact_energy,
            "collision": collision_energy,
        }

    def solve(
        self,
        contact: KinematicContact | DualJawContact | None = None,
        *,
        initial: torch.Tensor | None = None,
        max_iter: int = 100,
        tolerance_grad: float = 1e-9,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """用 L-BFGS 求一个准静态平衡状态。"""

        if max_iter <= 0:
            raise ValueError("max_iter 必须为正")
        start = self.x0 if initial is None else initial
        if start.shape != self.x0.shape:
            raise ValueError("initial 必须与静息网格同形")
        x = start.detach().clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS(
            [x],
            lr=0.8,
            max_iter=max_iter,
            tolerance_grad=tolerance_grad,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            terms = self.energy_terms(x, contact)
            total = sum(terms.values())
            total.backward()
            return total

        optimizer.step(closure)
        with torch.no_grad():
            terms = self.energy_terms(x, contact)
            diagnostics = {name: float(value) for name, value in terms.items()}
            diagnostics["total"] = sum(diagnostics.values())
            diagnostics["max_displacement"] = float(
                torch.linalg.vector_norm(x - self.x0, dim=1).max()
            )
        return x.detach(), diagnostics

    def flipped_face_fraction(self, x: torch.Tensor) -> float:
        """相对静息朝向发生翻转的三角形比例。"""

        tri = x[self.mesh.faces]
        normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
        rest = self.mesh.rest_face_normals
        dot = (normals * rest).sum(1)
        return float((dot <= 0).to(self.x0.dtype).mean())
