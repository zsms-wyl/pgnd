#!/usr/bin/env python
"""grasp3 组织体与原画面的同视角对比图：

相机内参投影（与源数据同一视角、像素级对齐）：
  左: 原始 RGB 帧 | 右: 同视角 3D 渲染（表面点纹理 + 白轮廓 + 台面灰网格）
  下: 原画面+白色轮廓描边 | 原画面+表面点半透明叠加

用法: python gen_tissue_camview.py [--zmax 1.0] [--frame 0]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

PROJ = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean")
OUT = PROJ / "experiments/log/mvp/video"
fx = fy = 864.96
cx, cy = 424, 240
H, W = 480, 848


def project_cam(pts):
    """真实相机内参投影（点云已在相机系）"""
    z = np.maximum(pts[:, 2], 1e-6)
    u = (pts[:, 0] / z * fx + cx).astype(int)
    v = (pts[:, 1] / z * fy + cy).astype(int)
    ok = (pts[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, ok


def draw_points(img, u, v, cols):
    """2x2 块画表面点（已按深度排序）"""
    img[v, u] = cols
    img[np.minimum(v + 1, H - 1), u] = cols
    img[v, np.minimum(u + 1, W - 1)] = cols
    img[np.minimum(v + 1, H - 1), np.minimum(u + 1, W - 1)] = cols


def draw_outline(img, u, v):
    """投影点集占位图 → 白色轮廓线"""
    occ = np.zeros((H, W), np.uint8)
    occ[v, u] = 255
    occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    occ = cv2.erode(occ, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cn in cnts:
        if cv2.contourArea(cn) > 40:
            cv2.polylines(img, [cn], True, (255, 255, 255), 2, cv2.LINE_AA)


def camview_render(pts, cols, plane_segs):
    """同视角 3D 渲染：台面网格 + 表面点纹理 + 白轮廓"""
    img = np.full((H, W, 3), 232, np.uint8)
    for s in plane_segs:
        seg_pts = np.stack([s[:3], s[3:]])
        u, v, ok = project_cam(seg_pts)
        if ok.all():
            cv2.line(img, (u[0], v[0]), (u[1], v[1]), (188, 188, 188), 1, cv2.LINE_AA)
    u, v, ok = project_cam(pts)
    if ok.sum() > 0:
        u, v = u[ok], v[ok]
        c = cols[ok]
        order = np.argsort(-pts[ok][:, 2])
        draw_points(img, u[order], v[order], c[order])
        draw_outline(img, u, v)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zmax", type=float, default=1.0, help="只画深度 < zmax 的表面点(米)")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--npz", default="tissue_body_irls_f0000.npz")
    ap.add_argument("--data", default="grasp3_small_processed")
    args = ap.parse_args()

    d = np.load(PROJ / "experiments/log/mvp" / args.npz)
    tpts, n, dpl = d["tissue_pts"], d["plane_n"], float(d["plane_d"])
    DATA = PROJ / f"experiments/log/data/{args.data}/episode_0000"
    rgb = cv2.imread(str(DATA / f"camera_0/rgb/{args.frame:06d}.jpg"))

    if "particles" in d.files and d["particles"].shape[0] > len(tpts):
        pts = d["particles"]
    else:
        pts = tpts
    near = pts[:, 2] < args.zmax
    pts = pts[near]
    us = np.clip(((pts[:, 0] / np.maximum(pts[:, 2], 1e-6)) * fx + cx), 0, W - 1).astype(int)
    vs = np.clip(((pts[:, 1] / np.maximum(pts[:, 2], 1e-6)) * fy + cy), 0, H - 1).astype(int)
    cols = rgb[vs, us]
    print(f"表面点 {len(pts)}（Z<{args.zmax}m）")

    # 台面网格（同 gen_tissue_outline.py）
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
        plane_segs.append(np.concatenate([x * u1 + gy[0] * u2 - dpl * n,
                                          x * u1 + gy[-1] * u2 - dpl * n]))
    for y in gy:
        plane_segs.append(np.concatenate([gx[0] * u1 + y * u2 - dpl * n,
                                          gx[-1] * u1 + y * u2 - dpl * n]))
    plane_segs = np.array(plane_segs)

    # ── 四个面板 ──
    render = camview_render(pts, cols, plane_segs)

    # 原画面 + 白轮廓
    ov_contour = rgb.copy()
    u, v, ok = project_cam(pts)
    draw_outline(ov_contour, u[ok], v[ok])

    # 原画面 + 表面点 50% 叠加
    ov_points = rgb.copy()
    u, v, ok = project_cam(pts)
    if ok.sum() > 0:
        u, v = u[ok], v[ok]
        c = cols[ok]
        order = np.argsort(-pts[ok][:, 2])
        u, v, c = u[order], v[order], c[order]
        ov_points[v, u] = (ov_points[v, u].astype(np.float32) * 0.5 + c * 0.5).astype(np.uint8)
        ov_points[np.minimum(v + 1, H - 1), u] = ov_points[v, u]
        ov_points[v, np.minimum(u + 1, W - 1)] = ov_points[v, u]
    draw_outline(ov_points, u, v)

    labels = [("原始画面", rgb), ("同视角 3D 渲染", render),
              ("原画面+白轮廓", ov_contour), ("原画面+表面点叠加", ov_points)]
    for i, (name, im) in enumerate(labels):
        cv2.putText(im, name, (18, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(im, name, (18, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 1, cv2.LINE_AA)
    grid = np.concatenate([
        np.concatenate([rgb, render], 1),
        np.concatenate([ov_contour, ov_points], 1),
    ], 0)
    tag = Path(args.npz).stem
    out = OUT / f"tissue_camview_{tag}_z{args.zmax}_f{args.frame:04d}.jpg"
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
