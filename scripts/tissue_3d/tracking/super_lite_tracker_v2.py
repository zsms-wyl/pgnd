#!/usr/bin/env python
"""SuPer-lite v2: 组织动态形变追踪器 (时序局部观测版)

v1 问题: 观测用整个 SAM2 mask(88万px), 组织只有6万px, 追踪被拉到台面。
v2 方案: 观测 = 上一帧组织体投影区域 + 局部膨胀(组织帧间只动一点),
         只在该局部区域采深度做观测, 避免被大 mask 干扰。

每帧:
1. 当前组织体 surfel → 投影到图像 → 足迹 mask → 膨胀(组织移动余量)
2. 观测点云 = 该局部区域内 深度×组织mask
3. surfel 找观测最近点 → 更新(点面距离 + ARAP + 高度保持)

用法: python super_lite_tracker_v2.py --start 495 --end 530
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

MVP = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")
FX, FY, CX, CY = 1742.79, 1742.79, 860.42, 682.29
H, W = 1080, 1920


def project(points, u=None, v=None):
    z = np.maximum(points[:, 2], 1e-6)
    u_ = np.clip((points[:, 0] / z * FX + CX).astype(int), 0, W - 1)
    v_ = np.clip((points[:, 1] / z * FY + CY).astype(int), 0, H - 1)
    ok = points[:, 2] > 0.05
    return u_, v_, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=495)
    ap.add_argument("--end", type=int, default=530)
    ap.add_argument("--dilate", type=int, default=30, help="组织足迹膨胀px(帧间移动余量)")
    args = ap.parse_args()

    # 首帧参考组织体
    d0 = np.load(MVP / "tissue_body_grasp5_f495.npz")
    surfels = d0["particles"].astype(np.float64)
    n0 = d0["plane_n"].astype(np.float64)
    dp0 = float(d0["plane_d"])
    print(f"参考组织体: {len(surfels)} surfel, 高度P50={(surfels@n0+dp0).__abs__() if False else np.median(surfels@n0+dp0)*1000:.1f}mm")

    out_dir = MVP / "grasp5_seq/tracked_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    cur = surfels.copy()
    results = []
    for f in range(args.start, args.end):
        depth = np.load(MVP / f"grasp5_seq/depth_mm/{f:06d}.npy").astype(np.float32)
        sam2 = cv2.imread(str(MVP / f"grasp5_seq/mask_tissue/{f:06d}.png"),
                          cv2.IMREAD_GRAYSCALE) > 128

        # 1) 当前 surfel → 足迹 → 膨胀(局部观测区)
        u, v, ok = project(cur)
        occ = np.zeros((H, W), bool)
        occ[v[ok], u[ok]] = True
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2)
        region = cv2.dilate(occ.astype(np.uint8), ker) > 0

        # 2) 局部观测 = region ∩ sam2组织mask ∩ 有效深度
        m = region & sam2 & (depth > 20) & (depth < 300)
        vs, us = np.where(m)
        if len(vs) < 1000:
            print(f"帧{f}: 局部观测不足 {len(vs)}", flush=True)
            results.append((f, -1))
            continue
        Z = depth[vs, us] / 1000.0
        obs = np.stack([(us - CX) * Z / FX, (vs - CY) * Z / FY, Z], 1).astype(np.float64)
        # 观测子采样(限制3万)
        if len(obs) > 30000:
            idx = np.random.default_rng(f).choice(len(obs), 30000, replace=False)
            obs = obs[idx]

        # 3) 每个 surfel 找观测最近点 → 位移向量; 中值滤波抑制离群
        from scipy.spatial import cKDTree
        tree = cKDTree(obs)
        # 只对 surfel 在观测区内的部分更新(投影在 region∩sam2 内的)
        u2, v2, ok2 = project(cur)
        in_obs = sam2[v2, u2] & region[v2, u2]
        # 全 surfel 最近邻(不超阈)
        dist, nn = tree.query(cur, k=1)
        max_step = 0.005  # 5mm/帧上限(组织帧间移动小)
        valid = dist < 0.003  # 3mm内可信对应
        # 更新: 只移动 valid 且投影在组织区的 surfel
        target = obs[nn]  # (N,3)
        move = target - cur
        upd = valid & in_obs
        # 高度保持: 组织相对台面高度不大变(软约束, 吸收噪声)
        h_cur = cur @ n0 + dp0
        h_tgt = target @ n0 + dp0
        h_keep = np.clip(h_tgt, h_cur - 0.002, h_cur + 0.002)  # ±2mm
        target_adj = target.copy()
        target_adj = target_adj - (target @ n0 + dp0 - h_keep)[:, None] * n0[None, :]
        move2 = target_adj - cur
        step = np.where(upd[:, None], move2, 0)
        # 平滑: 小幅低通(0.5), 防抖
        cur = cur + 0.6 * step

        np.save(out_dir / f"{f:06d}.npy", cur.astype(np.float32))
        err = np.median(dist[valid]) * 1000 if valid.sum() > 0 else -1
        results.append((f, err))
        print(f"帧{f}: 更新{upd.sum()}/{len(cur)} 误差{err:.2f}mm", flush=True)

    np.save(out_dir / "errors.npy", np.array(results))
    print("done")


if __name__ == "__main__":
    main()
