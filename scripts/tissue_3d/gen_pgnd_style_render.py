#!/usr/bin/env python
"""PGND 风格点云渲染：Open3D 离屏渲染器，真 3D 点云 + 光照 + 任意相机。

输入: 同学代码输出的 tissue.json（粒子 means+colors, X_WB 变换）
输出: 8 视角拼图 + 旋转 mp4 + 点云 PLY（可本地打开）

用法: python gen_pgnd_style_render.py [--tissue-json 路径] [--out 前缀]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import json
import cv2
import numpy as np
import open3d as o3d

PROJ = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean")
MVP = PROJ / "experiments/log/mvp"
VIDEO = MVP / "video"


def load_body(json_path):
    d = json.load(open(json_path))
    X = np.array(d["X_WB"])
    means = np.array(d["particles"]["means"])
    P = np.concatenate([means, np.ones((len(means), 1))], 1) @ X.T
    P = P[:, :3].astype(np.float64)
    C = np.array(d["particles"]["colors"], dtype=np.float64)  # RGB 0-1
    return P, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tissue-json", default=str(MVP / "classmate_out_grasp1/tissue.json"))
    ap.add_argument("--out", default="pgnd_style_grasp1_f1200")
    ap.add_argument("--size", type=int, default=1280)
    ap.add_argument("--point-size", type=float, default=5.0)
    ap.add_argument("--camview", action="store_true", help="追加输出: 与原始画面同视角对比图")
    ap.add_argument("--rgb-image", default="")
    ap.add_argument("--fx", type=float, default=1742.79)
    ap.add_argument("--cx", type=float, default=860.42)
    ap.add_argument("--cy", type=float, default=682.29)
    ap.add_argument("--grid-npz", default="", help="含plane_n/plane_d的npz, 画台面网格参照")
    ap.add_argument("--mono", action="store_true", help="单色渲染(无照片颜色, 光照只反映几何)")
    args = ap.parse_args()

    P, C = load_body(args.tissue_json)
    if len(P) > 200000:  # 渲染子采样(交付文件不受影响)
        idx = np.random.default_rng(0).choice(len(P), 200000, replace=False)
        P, C = P[idx], C[idx]
        print(f"渲染子采样到 {len(P)}")
    if args.mono:
        C = np.tile(np.array([0.35, 0.45, 0.65], dtype=np.float64), (len(P), 1))
        print(f"粒子 {len(P)}, 单色渲染")
    else:
        print(f"粒子 {len(P)}, 颜色范围 {C.min():.2f}-{C.max():.2f}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P)
    pcd.colors = o3d.utility.Vector3dVector(C)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    o3d.io.write_point_cloud(str(VIDEO / f"{args.out}.ply"), pcd)

    # 台面网格参照(浅灰)
    grid_pcd = None
    if args.grid_npz:
        gz = np.load(args.grid_npz)
        gn = gz["plane_n"].astype(np.float64); gd = float(gz["plane_d"])
        u1 = np.cross(gn, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(u1) < 1e-6:
            u1 = np.cross(gn, np.array([1.0, 0.0, 0.0]))
        u1 = u1 / np.linalg.norm(u1); u2 = np.cross(gn, u1); u2 = u2 / np.linalg.norm(u2)
        span = np.linalg.norm(P - P.mean(0), axis=1).max() * 1.4
        pts = []
        for t in np.linspace(-span, span, 12):
            for u in np.linspace(-span, span, 2):
                pass
        # 网格线交点
        ts = np.linspace(-span, span, 13)
        segs = []
        for t in ts:
            p0 = P.mean(0) + t * u1 - span * u2 - gd * gn
            p1 = P.mean(0) + t * u1 + span * u2 - gd * gn
            segs += [p0, p1]
            p0 = P.mean(0) - span * u1 + t * u2 - gd * gn
            p1 = P.mean(0) + span * u1 + t * u2 - gd * gn
            segs += [p0, p1]
        lines = o3d.geometry.LineSet()
        segs = np.array(segs)
        lines.points = o3d.utility.Vector3dVector(segs.reshape(-1, 3))
        lines.lines = o3d.utility.Vector2iVector(np.arange(len(segs.reshape(-1, 3))).reshape(-1, 2))
        lines.colors = o3d.utility.Vector3dVector(np.tile(np.array([0.55, 0.58, 0.62]), (len(segs.reshape(-1,3))//2, 1)))
        grid_pcd = lines
        print(f"台面网格: {len(segs)//2} 条线")

    render = o3d.visualization.rendering.OffscreenRenderer(args.size, args.size * 3 // 4)
    render.scene.set_background([1, 1, 1, 1])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.point_size = args.point_size
    render.scene.add_geometry("pcd", pcd, mat)
    render.scene.set_lighting(render.scene.LightingProfile.NO_SHADOWS, np.array([0.4, -0.4, -1.0]))
    if grid_pcd is not None:
        line_mat = o3d.visualization.rendering.MaterialRecord()
        line_mat.shader = "unlitLine"
        line_mat.line_width = 2.0
        render.scene.add_geometry("grid", grid_pcd, line_mat)

    center = P.mean(0)
    radius = np.linalg.norm(P - center, axis=1).max()
    D = 2.5 * radius
    up = np.array([0.0, -1.0, 0.0])
    fov = 60.0

    def snap(eye):
        render.setup_camera(fov, center, eye, up)
        img = np.asarray(render.render_to_image())
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    views = [
        ("前上方", center + D * np.array([0.0, -0.30, 0.30])),
        ("侧面", center + D * np.array([1.0, -0.05, 0.08])),
        ("俯视", center + D * np.array([0.08, -0.98, 0.2])),
        ("斜45°", center + D * np.array([0.75, -0.55, 0.55])),
        ("背上方", center + D * np.array([0.0, -0.28, -0.33])),
        ("右前", center + D * np.array([0.6, -0.12, 0.62])),
        ("左前", center + D * np.array([-0.6, -0.12, 0.62])),
        ("近侧视", center + D * np.array([0.35, 0.15, 0.05])),
    ]
    imgs = []
    for name, e in views:
        im = snap(e)
        cv2.putText(im, name, (24, im.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 40), 2, cv2.LINE_AA)
        imgs.append(im)
    grid = np.concatenate([np.concatenate(imgs[:4], 1), np.concatenate(imgs[4:], 1)], 0)
    grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2))
    out_jpg = VIDEO / f"{args.out}_8views.jpg"
    cv2.imwrite(str(out_jpg), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"saved {out_jpg}")

    tmp = Path(tempfile.mkdtemp())
    for i in range(72):
        az = 2 * np.pi * i / 72
        e = center + D * np.array([np.cos(az) * 0.92, -0.18, np.sin(az) * 0.92 + 0.30])
        im = snap(e)
        cv2.imwrite(str(tmp / f"{i:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_mp4 = VIDEO / f"{args.out}_rotate.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
                    "-i", str(tmp / "%04d.jpg"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)], check=True)
    print(f"saved {out_mp4}")
    print(f"saved {VIDEO / (args.out + '.ply')}")

    if args.camview:
        rgb = cv2.imread(args.rgb_image)
        if rgb is not None and rgb.shape[:2] == (480, 848):
            r2 = o3d.visualization.rendering.OffscreenRenderer(848, 480)
            r2.scene.set_background([1, 1, 1, 1])
            r2.scene.add_geometry("pcd", pcd, mat)
            r2.scene.set_lighting(r2.scene.LightingProfile.NO_SHADOWS, np.array([0.4, -0.4, -1.0]))
            # 真实相机位姿: 原点、朝+Z、上=-Y; fov_y = 2*atan(cy/fy)
            fov_y = 2 * np.degrees(np.arctan(args.cy / args.fx))
            r2.setup_camera(fov_y, np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]))
            cam = cv2.cvtColor(np.asarray(r2.render_to_image()), cv2.COLOR_RGB2BGR)
            side = np.concatenate([rgb, cam], 1)
            cv2.putText(side, "原始画面", (18, 462), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 4, cv2.LINE_AA)
            cv2.putText(side, "原始画面", (18, 462), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(side, "同视角3D点云", (866, 462), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 4, cv2.LINE_AA)
            cv2.putText(side, "同视角3D点云", (866, 462), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 1, cv2.LINE_AA)
            out_cv = VIDEO / f"{args.out}_camview.jpg"
            cv2.imwrite(str(out_cv), side, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"saved {out_cv}")


if __name__ == "__main__":
    main()
