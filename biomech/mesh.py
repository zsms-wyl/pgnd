"""表面三角网格的数据结构和最小构造工具。"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SurfaceMesh:
    """静息状态下的三角网格。

    坐标单位由调用方决定，但同一次实验内必须统一。真实数据建议使用米。
    """

    vertices: torch.Tensor
    faces: torch.Tensor

    def __post_init__(self) -> None:
        vertices = torch.as_tensor(self.vertices)
        faces = torch.as_tensor(self.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices 必须是 (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces 必须是 (F, 3)")
        if not vertices.is_floating_point():
            raise TypeError("vertices 必须是浮点数")
        if faces.dtype != torch.long:
            faces = faces.long()
        if faces.numel() and (int(faces.min()) < 0 or int(faces.max()) >= len(vertices)):
            raise ValueError("faces 含越界顶点索引")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)

    @property
    def edges(self) -> torch.Tensor:
        """返回去重后的无向边，形状 (E, 2)。"""

        f = self.faces
        edges = torch.cat((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]), dim=0)
        edges = torch.sort(edges, dim=1).values
        return torch.unique(edges, dim=0)

    @property
    def hinges(self) -> torch.Tensor:
        """Interior oriented hinges (edge a-b, opposite vertices c-d).

        Boundary edges have one face and are omitted.  More than two faces on
        an edge or inconsistent face winding would make dihedral bending
        ambiguous and is rejected.
        """

        incidence: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        for a, b, c in self.faces.detach().cpu().tolist():
            for start, end, opposite in ((a, b, c), (b, c, a), (c, a, b)):
                key = (min(start, end), max(start, end))
                incidence.setdefault(key, []).append((start, end, opposite))
        hinges = []
        for neighbors in incidence.values():
            if len(neighbors) > 2:
                raise ValueError("nonmanifold edge has more than two faces")
            if len(neighbors) == 2:
                (a, b, c), (other_a, other_b, d) = neighbors
                if (other_a, other_b) != (b, a):
                    raise ValueError("adjacent faces have inconsistent winding")
                hinges.append((a, b, c, d))
        return torch.as_tensor(hinges, dtype=torch.long, device=self.faces.device).reshape(-1, 4)

    @property
    def rest_face_normals(self) -> torch.Tensor:
        tri = self.vertices[self.faces]
        return torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)

    @property
    def vertex_normals(self) -> torch.Tensor:
        """面积加权的单位顶点法向。"""

        face_normals = self.rest_face_normals
        normals = torch.zeros_like(self.vertices)
        for corner in range(3):
            normals.index_add_(0, self.faces[:, corner], face_normals)
        return normals / torch.linalg.vector_norm(normals, dim=1, keepdim=True).clamp_min(1e-12)


def regular_grid_mesh(
    rows: int,
    cols: int,
    spacing: float,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> SurfaceMesh:
    """生成位于 XY 平面、中心在原点的规则三角网格。"""

    if rows < 2 or cols < 2:
        raise ValueError("rows 和 cols 至少为 2")
    if spacing <= 0:
        raise ValueError("spacing 必须为正")

    yy, xx = torch.meshgrid(
        torch.arange(rows, dtype=dtype, device=device),
        torch.arange(cols, dtype=dtype, device=device),
        indexing="ij",
    )
    xx = (xx - (cols - 1) / 2) * spacing
    yy = (yy - (rows - 1) / 2) * spacing
    vertices = torch.stack((xx, yy, torch.zeros_like(xx)), dim=-1).reshape(-1, 3)

    faces: list[list[int]] = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            b = a + 1
            d = (r + 1) * cols + c
            e = d + 1
            # 交替对角线，降低规则网格的方向偏置。
            if (r + c) % 2 == 0:
                faces.extend(([a, b, e], [a, e, d]))
            else:
                faces.extend(([a, b, d], [b, e, d]))
    return SurfaceMesh(vertices, torch.tensor(faces, dtype=torch.long, device=device))
