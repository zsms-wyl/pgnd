#!/usr/bin/env python
"""SuPer-lite: 组织动态形变追踪器 (纯 torch, 无重依赖)

核心: Embedded Deformation 非刚体配准
- 首帧组织体 = 参考 surfel 图 (来自静态构建的粒子)
- ED 节点: 在参考 surfel 上粗采样 + KNN 建图
- 每帧观测: 该帧深度×组织mask → 观测 surfel
- 求解 ED 节点形变(四元数+平移): 最小化
    E = w_d 点面距离(变形参考↔观测) + w_arap ARAP + w_rot 旋转正则
- 更新参考 surfel 位置, 输出每帧形变后的组织体

用法: python super_lite_tracker.py --start 495 --end 700
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

MVP = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")
FX, FY, CX, CY = 1742.79, 1742.79, 860.42, 682.29
H, W = 1080, 1920


def quat_to_rot(q):
    """(...,4) wxyz → (...,3,3)"""
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = torch.zeros(q.shape[:-1] + (3, 3), device=q.device)
    r[..., 0, 0] = 1 - 2 * (y * y + z * z)
    r[..., 0, 1] = 2 * (x * y - z * w)
    r[..., 0, 2] = 2 * (x * z + y * w)
    r[..., 1, 0] = 2 * (x * y + z * w)
    r[..., 1, 1] = 1 - 2 * (x * x + z * z)
    r[..., 1, 2] = 2 * (y * z - x * w)
    r[..., 2, 0] = 2 * (x * z - y * w)
    r[..., 2, 1] = 2 * (y * z + x * w)
    r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([
        torch.stack([z, -v[..., 2], v[..., 1]], -1),
        torch.stack([v[..., 2], z, -v[..., 0]], -1),
        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


class SuperLiteTracker:
    def __init__(self, surfels: np.ndarray, node_radius=0.005, node_every=0.008,
                 device="cuda", w_data=1.0, w_arap=10.0, w_rot=1.0):
        """surfels: (N,3) 首帧组织体粒子(世界/相机系)"""
        self.device = device
        self.surfels = torch.tensor(surfels, dtype=torch.float32, device=device)
        # ED 节点: 体素下采样
        from scipy.spatial import cKDTree
        self.node_radius = node_radius
        if len(surfels) > 5000:
            idx = np.random.default_rng(0).choice(len(surfels), 5000, replace=False)
            seeds = surfels[idx]
        else:
            seeds = surfels
        # 稀疏化节点(按node_every网格)
        keep = [0]
        for i in range(1, len(seeds)):
            if np.min(np.linalg.norm(seeds[keep] - seeds[i], axis=1)) > node_every:
                keep.append(i)
        nodes = seeds[keep] if len(keep) < len(seeds) else seeds
        self.g = torch.tensor(nodes, dtype=torch.float32, device=device)  # (J,3)
        print(f"surfels {len(self.surfels)}, ED nodes {len(self.g)}")
        # surfel→节点 KNN(局部变形影响)
        tree = cKDTree(nodes)
        k = min(8, len(nodes))
        dist, idx = tree.query(surfels, k=k)
        self.sf_knn = torch.tensor(idx, dtype=torch.long, device=device)      # (N,K)
        self.sf_dist = torch.tensor(dist, dtype=torch.float32, device=device)
        self.sf_w = torch.exp(-self.sf_dist / (node_radius * 3)).clone()      # (N,K)
        self.sf_w = self.sf_w / (self.sf_w.sum(1, keepdim=True) + 1e-8)
        # 节点间边(KNN建图, 用于ARAP)
        tree2 = cKDTree(nodes)
        k2 = min(10, len(nodes))
        _, idx2 = tree2.query(nodes, k=k2)
        self.edge_src = torch.tensor(idx2[:, 1:].reshape(-1), dtype=torch.long, device=device)
        self.edge_dst = torch.tensor(np.repeat(np.arange(len(nodes))[:, None], k2 - 1, 1).reshape(-1),
                                     dtype=torch.long, device=device)
        print(f"edges {len(self.edge_src)}")
        # 参考几何
        self.ref_surfels = self.surfels.clone()
        self.ref_edges_dx = self.g[self.edge_dst] - self.g[self.edge_src]     # (E,3)
        self.w_data = w_data
        self.w_arap = w_arap
        self.w_rot = w_rot
        self.iter = 0

    def deform(self, q, t):
        """按 ED 形变 surfel 与节点: 返回变形后 surfels (N,3)"""
        Rj = quat_to_rot(q)                     # (J,3,3)
        g = self.g                              # (J,3)
        # 每个 surfel 由 knn 节点影响: v' = sum w_j (R_j (v-g_j) + g_j + t_j)
        g_k = g[self.sf_knn]                     # (N,K,3)
        R_k = Rj[self.sf_knn]                    # (N,K,3,3)
        t_k = t[self.sf_knn]                     # (N,K,3)
        v = self.ref_surfels.unsqueeze(1)        # (N,1,3)
        d = v - g_k                              # (N,K,3)
        deformed = (R_k @ d.unsqueeze(-1)).squeeze(-1) + g_k + t_k   # (N,K,3)
        deformed = (deformed * self.sf_w.unsqueeze(-1)).sum(1)       # (N,3)
        return deformed

    def deform_nodes(self, q, t):
        Rj = quat_to_rot(q)
        g = self.g
        d = g.unsqueeze(1) - self.g[self.edge_src].unsqueeze(0)  # not used
        # 节点自身位置更新: g'_j = g_j + t_j (旋转已含在surfel变换里, 简化)
        return g + t

    def step(self, obs: np.ndarray, obs_normals=None, iters=80, lr=1e-2):
        """obs: (M,3) 该帧观测组织点云. 返回本帧平均点面距离(mm)."""
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        # 观测点法向近似(由观测点云PCA/knn? 简化: 用观测到参考的最近点, 点面距离近似用点到点)
        from scipy.spatial import cKDTree as _cKD
        tree_obs = _cKD(obs)
        # 预计算参考 surfel → 观测最近点索引(每步更新)
        # 参数
        J = len(self.g)
        q = torch.nn.Parameter(torch.zeros(J, 4, device=self.device))
        q.data[..., 0] = 1.0
        t = torch.nn.Parameter(torch.zeros(J, 3, device=self.device))
        opt = torch.optim.Adam([q, t], lr=lr)
        q_prev = q.detach().clone()

        for it in range(iters):
            opt.zero_grad()
            def_verts = self.deform(q, t)                     # (N,3)
            # 数据项: 变形surfel → 观测最近点 距离(用cpu cKDTree每10步重建)
            if it % 10 == 0 or it == 0:
                dv = def_verts.detach().cpu().numpy()
                _, nn = tree_obs.query(dv, k=1)
            nn_t = torch.tensor(nn, dtype=torch.long, device=self.device)
            target = obs_t[nn_t]                              # (N,3)
            d = def_verts - target
            data_loss = (d * d).sum(1).mean()
            # ARAP: 边长度保持 (参考边 vs 变形边)
            g_def = self.g + t                                # (J,3) (忽略旋转对节点自身影响, 简化)
            e_def = g_def[self.edge_dst] - g_def[self.edge_src]
            e_ref = self.ref_edges_dx
            arap_loss = ((e_def - e_ref) ** 2).sum(1).mean()
            # 旋转正则(接近单位四元数)
            rot_loss = ((1 - q ** 2).abs()).mean() * 0 + ((q.norm(dim=1) - 1) ** 2).mean()
            # 平移平滑
            loss = self.w_data * data_loss + self.w_arap * arap_loss + self.w_rot * rot_loss
            loss.backward()
            opt.step()
            q.data = q.data / (q.data.norm(dim=1, keepdim=True) + 1e-8)

        with torch.no_grad():
            def_verts = self.deform(q, t)
            self.ref_surfels = def_verts.clone()   # 参考前移
            dv = def_verts.detach().cpu().numpy()
            _, nn = tree_obs.query(dv, k=1)
            err_mm = np.median(np.linalg.norm(dv - obs[nn], axis=1)) * 1000
        self.iter += 1
        return err_mm, q.detach().cpu().numpy(), t.detach().cpu().numpy(), def_verts.detach().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=495)
    ap.add_argument("--end", type=int, default=700)
    ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args()

    # 首帧参考组织体(帧495静态构建粒子)
    d = np.load(MVP / "tissue_body_grasp5_f495.npz")
    surfels = d["particles"].astype(np.float32)
    tracker = SuperLiteTracker(surfels)

    # 逐帧观测组织点云
    out_dir = MVP / "grasp5_seq/tracked"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for f in range(args.start, args.end, args.every):
        depth = np.load(MVP / f"grasp5_seq/depth_mm/{f:06d}.npy").astype(np.float32)
        mask = cv2.imread(str(MVP / f"grasp5_seq/mask_tissue/{f:06d}.png"),
                          cv2.IMREAD_GRAYSCALE) > 128
        m = mask & (depth > 20) & (depth < 300)
        vs, us = np.where(m)
        if len(vs) < 100:
            print(f"帧{f}: 观测点数不足 {len(vs)}"); continue
        Z = depth[vs, us] / 1000.0
        obs = np.stack([(us - CX) * Z / FX, (vs - CY) * Z / FY, Z], 1).astype(np.float32)
        if len(obs) > 30000:  # 子采样保持速度
            idx = np.random.default_rng(f).choice(len(obs), 30000, replace=False)
            obs = obs[idx]
        err, q, t, def_verts = tracker.step(obs, iters=60)
        np.save(out_dir / f"{f:06d}.npy", def_verts.astype(np.float32))
        results.append((f, err))
        print(f"帧{f}: 点面误差 {err:.2f}mm", flush=True)
    np.save(out_dir / "errors.npy", np.array(results))
    print("done")


if __name__ == "__main__":
    main()
