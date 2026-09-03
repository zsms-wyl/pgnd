#!/usr/bin/env python
"""把拟合的台面平面叠加到原始画面上（同视角）。

平面 = 每条像素视线与平面求交；被组织粒子遮挡处不画(z-test)；加5cm网格线透视显示。
用法: python gen_plane_overlay.py [--npz tissue_body_classmate_f1200.npz]
"""
import argparse
from pathlib import Path

import cv2
import json
import numpy as np

PROJ = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean")
MVP = PROJ / "experiments/log/mvp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="tissue_body_classmate_f1200.npz")
    ap.add_argument("--frame", type=int, default=1200)
    ap.add_argument("--data", default="grasp1_processed")
    ap.add_argument("--fx", type=float, default=864.96)
    ap.add_argument("--cx", type=float, default=424.0)
    ap.add_argument("--cy", type=float, default=240.0)
    ap.add_argument("--image", default="")
    args = ap.parse_args()
    global fx, fy, cx, cy, H, W
    fx = fy = args.fx
    cx, cy = args.cx, args.cy

    d = np.load(MVP / args.npz)
    pts = d["particles"]
    n = d["plane_n"].astype(np.float64)
    dp = float(d["plane_d"])
    if args.image:
        rgb = cv2.imread(args.image)
    else:
        rgb = cv2.imread(str(PROJ / f"experiments/log/data/{args.data}/episode_0000/camera_0/rgb/{args.frame:06d}.jpg"))
    H, W = rgb.shape[:2]

    # ── 1. 每像素视线与平面求交 ──
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us, dtype=np.float64)], -1)
    denom = rays @ n
    t = np.where(np.abs(denom) > 1e-6, -dp / denom, np.nan)
    plane_z = np.where(t > 0, t, np.nan)

    # ── 2. 组织粒子投影深度(z-test) ──
    z_pts = pts[:, 2]
    u_pts = np.clip((pts[:, 0] / z_pts * fx + cx), 0, W - 1).astype(int)
    v_pts = np.clip((pts[:, 1] / z_pts * fy + cy), 0, H - 1).astype(int)
    occ = np.full((H, W), np.inf)
    # 逐像素最小粒子深度
    order = np.argsort(z_pts)
    for u, v, z in zip(u_pts[order], v_pts[order], z_pts[order]):
        if z < occ[v, u]:
            occ[v, u] = z

    # ── 3. 平面可见性: 平面在组织之前 ──
    visible = np.isfinite(plane_z) & (plane_z < occ + 0.005)

    # ── 4. 叠加 ──
    ov = rgb.copy().astype(np.float32)
    color = np.array([180, 220, 120], np.float32)  # 黄绿色
    alpha = 0.35
    m = visible
    ov[m] = ov[m] * (1 - alpha) + color * alpha
    ov = ov.astype(np.uint8)

    # ── 5. 平面网格线(5cm间距, 组织足迹范围) ──
    u1 = np.cross(n, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(u1) < 1e-6:
        u1 = np.cross(n, np.array([1.0, 0.0, 0.0]))
    u1 = u1 / np.linalg.norm(u1)
    u2 = np.cross(n, u1)
    u2 = u2 / np.linalg.norm(u2)
    xp, yp = pts @ u1, pts @ u2
    step = 0.05
    gx = np.arange(xp.min() - 0.05, xp.max() + 0.05, step)
    gy = np.arange(yp.min() - 0.05, yp.max() + 0.05, step)
    def proj(P):
        u = (P[:, 0] / P[:, 2] * fx + cx).astype(int)
        v = (P[:, 1] / P[:, 2] * fy + cy).astype(int)
        ok = (P[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return u, v, ok
    for x in gx:
        seg = np.stack([x * u1 + gy[0] * u2 - dp * n, x * u1 + gy[-1] * u2 - dp * n])
        u, v, ok = proj(seg)
        if ok.all():
            cv2.line(ov, (u[0], v[0]), (u[1], v[1]), (0, 200, 255), 1, cv2.LINE_AA)
    for y in gy:
        seg = np.stack([gx[0] * u1 + y * u2 - dp * n, gx[-1] * u1 + y * u2 - dp * n])
        u, v, ok = proj(seg)
        if ok.all():
            cv2.line(ov, (u[0], v[0]), (u[1], v[1]), (0, 200, 255), 1, cv2.LINE_AA)

    side = np.concatenate([rgb, ov], 1)
    for im, x0, t in [(side, 14, "原始画面"), (side, 862, "原图+拟合底平面(黄绿=平面可见区 青线=5cm网格)")]:
        cv2.putText(im, t, (x0, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, t, (x0, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 1, cv2.LINE_AA)
    out = MVP / "video" / f"plane_overlay_f{args.frame:04d}.jpg"
    cv2.imwrite(str(out), side, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"saved {out}")
    print(f"平面可见像素: {visible.sum()} ({visible.sum()/W/H*100:.1f}%)")


if __name__ == "__main__":
    main()
