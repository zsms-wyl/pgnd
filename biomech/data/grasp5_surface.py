"""直接读取 grasp5 跟踪表面，绕过伪造内部粒子。

该适配器不会写原数据，也不会使用未来帧填补当前帧：首帧必须可见，后续缺测只做
前向冻结。它适合真实数据 smoke test，但 grasp5 仍只有一次连续操作，不能用来宣称
跨操作泛化。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import Delaunay, cKDTree

from biomech.mesh import SurfaceMesh


@dataclass(frozen=True)
class SurfaceSequence:
    states: torch.Tensor
    mesh: SurfaceMesh
    tool_features: torch.Tensor
    frame_ids: torch.Tensor
    observed: torch.Tensor
    source_columns: torch.Tensor

    def __post_init__(self) -> None:
        if self.states.ndim != 3 or self.states.shape[-1] != 3:
            raise ValueError("states 必须是 (T, N, 3)")
        if self.states.shape[1:] != self.mesh.vertices.shape:
            raise ValueError("states 与 mesh 顶点不一致")
        if self.observed.shape != self.states.shape[:2]:
            raise ValueError("observed 必须是 (T, N)")
        if len(self.tool_features) != len(self.states):
            raise ValueError("tool_features 与 states 时间长度不一致")


def _triangulate_first_surface(
    vertices: np.ndarray,
    preferred_normal: np.ndarray,
    max_edge_factor: float,
) -> np.ndarray:
    centered = vertices - vertices.mean(0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    uv = centered @ vh[:2].T
    faces = Delaunay(uv).simplices.astype(np.int64)

    nearest = cKDTree(uv).query(uv, k=2)[0][:, 1]
    spacing = float(np.median(nearest[nearest > 0]))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("无法从首帧估计表面采样间距")
    tri = vertices[faces]
    edge_lengths = np.stack(
        (
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
        ),
        axis=1,
    )
    faces = faces[edge_lengths.max(1) <= max_edge_factor * spacing]
    if len(faces) == 0:
        raise ValueError("边长过滤后没有剩余三角面，请增大 max_edge_factor")

    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (normals @ preferred_normal) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces


def load_grasp5_surface(
    surface_npz: str | Path,
    tool_npz: str | Path,
    *,
    start: int = 0,
    stop: int | None = None,
    frame_step: int = 3,
    column_stride: int = 16,
    min_valid_fraction: float = 0.9,
    max_frame_jump_m: float = 0.005,
    max_edge_factor: float = 3.0,
    dtype: torch.dtype = torch.float64,
) -> SurfaceSequence:
    """加载固定身份表面列，并从首帧建立三角拓扑。

    所有索引都针对 `surf_columns.npz` 的时间轴。坐标保持原始相机系米制。
    """

    if frame_step <= 0 or column_stride <= 0:
        raise ValueError("frame_step 和 column_stride 必须为正")
    if not 0 < min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction 必须在 (0, 1] 内")
    if max_edge_factor <= 1:
        raise ValueError("max_edge_factor 必须大于 1")
    if max_frame_jump_m <= 0:
        raise ValueError("max_frame_jump_m 必须为正")

    surface_npz = Path(surface_npz)
    tool_npz = Path(tool_npz)
    surface_data = np.load(surface_npz)
    raw_surface = surface_data["surf"]
    raw_frames = surface_data["frames"].astype(np.int64)
    normal = surface_data["n0"].astype(np.float64)

    time_indices = np.arange(len(raw_surface))[slice(start, stop, frame_step)]
    if len(time_indices) < 2:
        raise ValueError("至少需要两帧")
    column_indices = np.arange(0, raw_surface.shape[1], column_stride)
    surface = raw_surface[time_indices][:, column_indices].astype(np.float64)
    observed = np.isfinite(surface).all(2)

    # 为保证因果性，首帧不可见的列直接丢弃；后续缺测只能沿用上一时刻。
    keep = observed[0] & (observed.mean(0) >= min_valid_fraction)
    surface = surface[:, keep]
    observed = observed[:, keep]
    column_indices = column_indices[keep]
    if surface.shape[1] < 3:
        raise ValueError("有效表面列不足 3 个")
    # 因果质量门：相对上一接受状态发生过大跳变时，将本帧标为未观测并冻结。
    # 下一帧仍与上一接受状态比较，因此单帧尖刺不会污染后续轨迹。
    for t in range(1, len(surface)):
        finite = observed[t]
        jump = np.linalg.norm(surface[t] - surface[t - 1], axis=1)
        accepted = finite & (jump <= max_frame_jump_m)
        surface[t, ~accepted] = surface[t - 1, ~accepted]
        observed[t] = accepted

    tool_data = np.load(tool_npz)
    tool_frames = tool_data["frames"].astype(np.int64)
    tool_lookup = {int(frame): i for i, frame in enumerate(tool_frames)}
    selected_frames = raw_frames[time_indices]
    missing_tool = [int(frame) for frame in selected_frames if int(frame) not in tool_lookup]
    if missing_tool:
        raise ValueError(f"工具序列缺少 {len(missing_tool)} 个对应帧")
    tool_rows = np.asarray([tool_lookup[int(frame)] for frame in selected_frames])
    tool_features = tool_data["feat"][tool_rows].astype(np.float64)

    normal = normal / np.linalg.norm(normal)
    faces = _triangulate_first_surface(surface[0], normal, max_edge_factor)
    states_t = torch.as_tensor(surface, dtype=dtype)
    mesh = SurfaceMesh(states_t[0], torch.as_tensor(faces, dtype=torch.long))
    return SurfaceSequence(
        states=states_t,
        mesh=mesh,
        tool_features=torch.as_tensor(tool_features, dtype=dtype),
        frame_ids=torch.as_tensor(selected_frames, dtype=torch.long),
        observed=torch.as_tensor(observed, dtype=torch.bool),
        source_columns=torch.as_tensor(column_indices, dtype=torch.long),
    )
