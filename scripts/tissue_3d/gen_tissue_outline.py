#!/usr/bin/env python
"""grasp3 组织体轮廓清晰化渲染：

- 只画组织表面点（真实 RGB 纹理色），不再画体积粒子
- 每个视角计算投影点集的轮廓，用白色粗线描边
- 台面拟合平面画成浅灰网格作几何参照
- 输出 8 视角拼图 + 旋转 mp4 + RGB 掩膜对照图

用法: python gen_tissue_outline.py [--zmax 1.0] [--frame 0]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJ = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean")
OUT = PROJ / "experiments/log/mvp/video"
fx = fy = 864.96
cx, cy = 424, 240
H, W = 480, 848
SIZE = (1000, 780)
FOV = 50.0  # 度


def render_view(pts, cols, eye, center, plane_segs, size=SIZE, f=None, show_grid=False):
    """投影渲染：表面点(2x2块) + 白色轮廓线 + 可选台面平面网格。"""
    h, w = size[1], size[0]
    if f is None:
        f = (h / 2) / np.tan(np.deg2rad(FOV) / 2)
    zax = center - eye
    zax = zax / np.linalg.norm(zax)
    up = np.array([0.0, -1.0, 0.0])
    xax = np.cross(up, zax)
    xax = xax / np.linalg.norm(xax)
    yax = np.cross(zax, xax)
    R = np.stack([xax, yax, zax])
    img = np.full((h, w, 3), 232, np.uint8)

    def proj(P):
        Q = P @ R.T - eye @ R.T
        zc = Q[:, 2]
        u = (Q[:, 0] / np.maximum(zc, 1e-6) * f + w / 2).astype(int)
        v = (-Q[:, 1] / np.maximum(zc, 1e-6) * f + h / 2).astype(int)
        ok = (zc > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return u, v, zc, ok

    # ── 1. 台面平面网格（可选，默认关）──
    if show_grid:
        for s in plane_segs:
            (u0, v0, z0, ok0), (u1, v1, z1, ok1) = proj(s[:3][None, :]), proj(s[3:][None, :])
            if ok0[0] and ok1[0]:
                cv2.line(img, (u0[0], v0[0]), (u1[0], v1[0]), (188, 188, 188), 1, cv2.LINE_AA)

    # ── 2. 组织表面点（RGB 纹理，2x2 块，按深度排序）──
    u, v, zc, ok = proj(pts)
    if ok.sum() > 0:
        u, v, zc = u[ok], v[ok], zc[ok]
        c = cols[ok]
        order = np.argsort(-zc)
        u, v, c = u[order], v[order], c[order]
        img[v, u] = c
        img[np.minimum(v + 1, h - 1), u] = c
        img[v, np.minimum(u + 1, w - 1)] = c
        img[np.minimum(v + 1, h - 1), np.minimum(u + 1, w - 1)] = c

        # ── 3. 白色轮廓线：投影点集占位图 → 形态学边缘 → 轮廓描边 ──
        occ = np.zeros((h, w), np.uint8)
        occ[v, u] = 255
        occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
        occ = cv2.erode(occ, np.ones((3, 3), np.uint8))  # 闭合小洞
        cnts, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cn in cnts:
            if cv2.contourArea(cn) > 40:
                cv2.polylines(img, [cn], True, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zmax", type=float, default=1.0, help="只画深度 < zmax 的表面点(米)")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--npz", default="tissue_body_irls_f0000.npz")
    ap.add_argument("--data", default="grasp3_small_processed")
    ap.add_argument("--grid", action="store_true", help="显示台面平面网格(默认关)")
    args = ap.parse_args()

    d = np.load(PROJ / "experiments/log/mvp" / args.npz)
    tpts, n, dpl = d["tissue_pts"], d["plane_n"], float(d["plane_d"])
    DATA = PROJ / f"experiments/log/data/{args.data}/episode_0000"
    rgb = cv2.imread(str(DATA / f"camera_0/rgb/{args.frame:06d}.jpg"))
    mask = cv2.imread(str(DATA / f"camera_0/mask_tissue/{args.frame:06d}.png"), cv2.IMREAD_UNCHANGED)

    # 优先画完整粒子体（RGB 纹理色），否则画表面点
    if "particles" in d.files and d["particles"].shape[0] > len(tpts):
        pts = d["particles"]
    else:
        pts = tpts
    near = pts[:, 2] < args.zmax
    pts = pts[near]
    us = np.clip(((pts[:, 0] / np.maximum(pts[:, 2], 1e-6)) * fx + cx), 0, W - 1).astype(int)
    vs = np.clip(((pts[:, 1] / np.maximum(pts[:, 2], 1e-6)) * fy + cy), 0, H - 1).astype(int)
    cols = rgb[vs, us]
    print(f"渲染点 {len(pts)}（Z<{args.zmax}m，{'粒子体' if len(pts) > len(tpts) else '表面点'}）")

    # ── 台面平面网格线段（组织足迹范围，间隔 30mm）──
    u1 = np.cross(n, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(u1) < 1e-6:
        u1 = np.cross(n, np.array([1.0, 0.0, 0.0]))
    u1 = u1 / np.linalg.norm(u1)
    u2 = np.cross(n, u1)
    u2 = u2 / np.linalg.norm(u2)
    xp, yp = pts @ u1, pts @ u2
    step = 0.03
    gx = np.arange(xp.min() - step, xp.max() + step, step)
    gy = np.arange(yp.min() - step, yp.max() + step, step)
    plane_segs = []
    for x in gx:
        p0 = x * u1 + gy[0] * u2 - dpl * n
        p1 = x * u1 + gy[-1] * u2 - dpl * n
        plane_segs.append(np.concatenate([p0, p1]))
    for y in gy:
        p0 = gx[0] * u1 + y * u2 - dpl * n
        p1 = gx[-1] * u1 + y * u2 - dpl * n
        plane_segs.append(np.concatenate([p0, p1]))
    plane_segs = np.array(plane_segs)

    center = pts.mean(0)
    radius = np.linalg.norm(pts - center, axis=1).max()
    D = 2.2 * radius
    h, w = SIZE[1], SIZE[0]
    f = (h / 2) / np.tan(np.deg2rad(FOV) / 2)

    # ── 8 视角拼图 ──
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
        im = render_view(pts, cols, e, center, plane_segs, f=f, show_grid=args.grid)
        cv2.putText(im, name, (24, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 60), 2, cv2.LINE_AA)
        imgs.append(im)
    grid = np.concatenate([np.concatenate(imgs[:4], 1), np.concatenate(imgs[4:], 1)], 0)
    tag = Path(args.npz).stem
    out_jpg = OUT / f"tissue_outline_{tag}_z{args.zmax}_8views.jpg"
    cv2.imwrite(str(out_jpg), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"saved {out_jpg}")

    # ── RGB + 掩膜轮廓对照图 ──
    m = (mask > 128).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ov = rgb.copy()
    for cn in cnts:
        if cv2.contourArea(cn) > 200:
            cv2.polylines(ov, [cn], True, (255, 255, 255), 2)
    out_rgb = OUT / f"tissue_outline_{tag}_rgb_frame{args.frame:04d}.jpg"
    cv2.imwrite(str(out_rgb), ov, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"saved {out_rgb}")

    # ── 旋转视频 ──
    tmp = Path(tempfile.mkdtemp())
    n_frames = 72
    for i in range(n_frames):
        az = 2 * np.pi * i / n_frames
        e = center + D * np.array([np.cos(az) * 0.92, -0.18, np.sin(az) * 0.92 + 0.30])
        im = render_view(pts, cols, e, center, plane_segs, f=f, show_grid=args.grid)
        cv2.imwrite(str(tmp / f"{i:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_mp4 = OUT / f"tissue_outline_{tag}_z{args.zmax}_rotate.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
                    "-i", str(tmp / "%04d.jpg"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)], check=True)
    print(f"saved {out_mp4}")


if __name__ == "__main__":
    main()
