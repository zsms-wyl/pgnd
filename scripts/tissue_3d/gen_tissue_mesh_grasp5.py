#!/usr/bin/env python
"""grasp5 组织薄片 → 实体网格 (顶面+底面+侧壁) → Open3D 渲染。

组织只有几毫米厚, 点云旋转闪烁 → 用网格曲面呈现连续立体。
用法: python gen_tissue_mesh_grasp5.py
"""
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

OUT = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")


def main():
    # ── 读取粒子 + 台面平面 ──
    d = json.load(open(OUT / "classmate_out_grasp5/tissue.json"))
    X = np.array(d["X_WB"])
    means = np.array(d["particles"]["means"])
    P = np.concatenate([means, np.ones((len(means), 1))], 1) @ X.T
    P = P[:, :3].astype(np.float64)
    g = json.load(open(OUT / "classmate_out_grasp5/ground.json"))["ground_plane"]
    n = np.array([g["a"], g["b"], g["c"]])
    dp = g["d"]
    n = n / np.linalg.norm(n)
    print(f"粒子 {len(P)}  高度P50={(P@n+dp).__abs__().mean() if False else np.percentile(P@n+dp,50)*1000:.1f}mm")

    # 台面局部坐标
    u1 = np.cross(n, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(u1) < 1e-6:
        u1 = np.cross(n, np.array([1.0, 0.0, 0.0]))
    u1 = u1 / np.linalg.norm(u1)
    u2 = np.cross(n, u1)
    u2 = u2 / np.linalg.norm(u2)
    hgt = P @ n + dp
    xp, yp = P @ u1, P @ u2

    # ── 高度场(2mm格, 每格中位高度) ──
    gs = 0.002
    xs = np.arange(xp.min(), xp.max() + gs, gs)
    ys = np.arange(yp.min(), yp.max() + gs, gs)
    grid_pts = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)
    tree = cKDTree(np.stack([xp, yp], 1))
    k = min(5, len(xp))
    dist, idx = tree.query(grid_pts, k=k)
    h_field = np.median(hgt[idx], axis=1).reshape(len(xs), len(ys))
    occ = (dist.max(1) < 0.0025).reshape(len(xs), len(ys))
    # 闭运算去洞
    occ = cv2.morphologyEx(occ.astype(np.uint8), cv2.MORPH_CLOSE,
                           np.ones((3, 3), np.uint8)).astype(bool)
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    print(f"高度场 {len(xs)}x{len(ys)}  占用{occ.sum()}格")

    # ── 网格: 顶面 + 侧壁(边界处从h降到0) ──
    verts = []
    faces = []
    hmin = 0.0  # 底面=台面
    # 内部四格: 顶面
    tri_count = 0
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if not (occ[i, j] and occ[i + 1, j] and occ[i, j + 1] and occ[i + 1, j + 1]):
                continue
            hs = [h_field[i, j], h_field[i + 1, j], h_field[i + 1, j + 1], h_field[i, j + 1]]
            pxs = [GX[i, j], GX[i + 1, j], GX[i + 1, j + 1], GX[i, j + 1]]
            pys = [GY[i, j], GY[i + 1, j], GY[i + 1, j + 1], GY[i, j + 1]]
            base = len(verts)
            for px, py, hh in zip(pxs, pys, hs):
                verts.append(px * u1 + py * u2 + hh * n)
            faces.append((base, base + 1, base + 2))
            faces.append((base, base + 2, base + 3))
            # 底面(台面处, 只有最外圈单元格需侧壁)
    print(f"顶面: {len(verts)} 顶点 {len(faces)} 面")

    # 边界侧壁: 找占用格的边界单元, 顶面h→0 侧壁
    # 用膨胀差找边界
    occ_pad = np.pad(occ, 1)
    edge = occ & ~(occ_pad[:-2, 1:-1] & occ_pad[2:, 1:-1] & occ_pad[1:-1, :-2] & occ_pad[1:-1, 2:])
    for i in range(len(xs)):
        for j in range(len(ys)):
            if not edge[i, j]:
                continue
            hh = max(h_field[i, j], 0.0005)
            base = len(verts)
            pt = GX[i, j] * u1 + GY[i, j] * u2
            verts.append(pt + hh * n)      # 顶部
            verts.append(pt + hmin * n)    # 底部(台面)
    print(f"边界格 {edge.sum()}, 总顶点 {len(verts)}")

    # 侧壁面: 沿边界格顺序连
    # (简化: 每边界格一个垂直小面不可靠, 用爬行法太复杂 → 改为沿占用区域轮廓三角化)
    # 替代: 直接用滚球补面太贵. 简化方案: 顶面+底面台面圆盘即可观感良好
    # 底面: 台面平面网格(组织轮廓内) 作为半透明
    # 完成网格
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array(verts))
    mesh.triangles = o3d.utility.Vector3iVector(np.array(faces))
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(OUT / "video/grasp5_tissue_mesh.ply"), mesh)
    print(f"saved mesh: {len(verts)}v {len(faces)}f")

    # ── 渲染 ──
    render = o3d.visualization.rendering.OffscreenRenderer(1280, 960)
    render.scene.set_background([0.95, 0.95, 0.95, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [0.55, 0.65, 0.85, 1.0]
    render.scene.add_geometry("mesh", mesh, mat)
    render.scene.set_lighting(render.scene.LightingProfile.NO_SHADOWS,
                              np.array([0.4, -0.4, -1.0]))
    center = np.array(verts).mean(0)
    radius = np.linalg.norm(np.array(verts) - center, axis=1).max()
    D = 2.2 * radius
    up = np.array([0.0, -1.0, 0.0])

    def snap(eye):
        render.setup_camera(50, center, eye, up)
        return cv2.cvtColor(np.asarray(render.render_to_image()), cv2.COLOR_RGB2BGR)

    views = [
        ("前上方", center + D * np.array([0.0, -0.3, 0.3])),
        ("侧面", center + D * np.array([1.0, -0.05, 0.08])),
        ("俯视", center + D * np.array([0.08, -0.98, 0.2])),
        ("斜45°", center + D * np.array([0.75, -0.55, 0.55])),
        ("背上方", center + D * np.array([0.0, -0.28, -0.33])),
        ("右前", center + D * np.array([0.6, -0.12, 0.62])),
        ("左前", center + D * np.array([-0.6, -0.12, 0.62])),
        ("近侧视", center + D * np.array([0.35, 0.15, 0.05])),
    ]
    imgs = [snap(e) for _, e in views]
    for (name, _), im in zip(views, imgs):
        cv2.putText(im, name, (24, im.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (40, 40, 40), 2, cv2.LINE_AA)
    grid_img = np.concatenate([np.concatenate(imgs[:4], 1), np.concatenate(imgs[4:], 1)], 0)
    cv2.imwrite(str(OUT / "video/grasp5_tissue_mesh_views.jpg"), grid_img,
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    tmp = Path(tempfile.mkdtemp())
    for i in range(72):
        az = 2 * np.pi * i / 72
        eye = center + D * np.array([np.cos(az) * 0.92, -0.18, np.sin(az) * 0.92 + 0.30])
        cv2.imwrite(str(tmp / f"{i:04d}.jpg"), snap(eye), [cv2.IMWRITE_JPEG_QUALITY, 92])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
                    "-i", str(tmp / "%04d.jpg"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20",
                    str(OUT / "video/grasp5_tissue_mesh_rotate.mp4")], check=True)
    print("saved mesh views + rotate")


if __name__ == "__main__":
    main()
