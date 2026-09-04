#!/usr/bin/env python
"""grasp5 抓取段逐帧组织体构建 (进程内+平面复用优化版)

相对 grasp5_dynamic_build.py 的优化:
1. 同学管线 import 到进程内循环(免每帧 subprocess 冷启动 ~7s)
2. 底面平面只算一次(帧495, 相机+台面静止)全段复用
3. 保留 SAM2 逐帧分割 + IoU 语义传播(实测 0.99 稳定)

输出: mvp/grasp5_seq/bodies/<f>.npy
用法: CUDA_VISIBLE_DEVICES=4 python grasp5_batch_build_fast.py --start 496 --end 1320
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJ = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean")
MVP = PROJ / "experiments/log/mvp"
sys.path.insert(0, str(PROJ))  # 使 build_super_bodies 可 import
import open3d as o3d  # noqa
from scipy.spatial import cKDTree  # noqa

FX, FY, CX, CY = 1742.79, 1742.79, 860.42, 682.29
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]], dtype=np.float32)
H, W = 1080, 1920
RADIUS = 0.0005
T_THICK = 0.02
T_MIN = 0.0008
VSTEP = RADIUS * 2
PMAX = 500000


def backproject(depth_m, mask):
    valid = mask & np.isfinite(depth_m) & (depth_m > 0)
    vs, us = np.nonzero(valid)
    z = depth_m[vs, us]
    x = (us.astype(np.float32) - CX) * z / FX
    y = (vs.astype(np.float32) - CY) * z / FY
    return np.stack([x, y, z], 1).astype(np.float32), np.stack([us, vs], 1).astype(np.int32)


def voxel_down(points, pixels, size=0.0015):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    down = pcd.voxel_down_sample(voxel_size=size)
    dp = np.asarray(down.points, dtype=np.float32)
    if len(dp) == 0 or len(dp) == len(points):
        return points, pixels
    # 最近邻恢复像素(粗) — 颜色不需要, 只用几何, 直接返回点
    return dp, None


def fill_particles_fast(tp_ds, tissue_mask, plane, k, depth_mm_map):
    """核心: 高度场 + 分层粒子 (同学 fill_depth_shaped_particles 的等价快速版)

    plane: (4,) 归一化 (n, d); tp_ds: 组织表面降采样点
    """
    normal = plane[:3]
    signed = tp_ds @ normal + plane[3]
    # 平面局部系
    proj = tp_ds - signed[:, None] * normal[None, :]
    origin = proj.mean(0)
    centered = proj - origin
    cov = centered.T @ centered / max(len(centered), 1)
    _, eig = np.linalg.eigh(cov)
    ax = eig[:, -1] - np.dot(eig[:, -1], normal) * normal
    ax /= np.linalg.norm(ax)
    ay = np.cross(normal, ax)
    ay /= np.linalg.norm(ay)
    fp = np.stack([centered @ ax, centered @ ay], 1)
    # 网格范围 = mask 的视线-平面交点 (覆盖全组织, 不依赖表面点)
    vs_m, us_m = np.nonzero(tissue_mask)
    rays = np.stack([(us_m.astype(np.float64) - CX) / FX,
                     (vs_m.astype(np.float64) - CY) / FY,
                     np.ones_like(us_m, dtype=np.float64)], 1)
    denom = rays @ normal
    tm = -plane[3] / np.where(np.abs(denom) > 1e-6, denom, np.nan)
    okm = np.isfinite(tm) & (tm > 0.1) & (tm < 2.0)
    pm = rays[okm] * tm[okm, None]
    c_m = pm - origin[None, :]
    fp_m = np.stack([c_m @ ax, c_m @ ay], 1).astype(np.float32)
    xs = np.arange(fp_m[:, 0].min(), fp_m[:, 0].max() + VSTEP, VSTEP)
    ys = np.arange(fp_m[:, 1].min(), fp_m[:, 1].max() + VSTEP, VSTEP)
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    gc = np.stack([GX.ravel(), GY.ravel()], 1)
    tree = cKDTree(fp)
    kk = min(8, len(fp))
    dist, idx = tree.query(gc, k=kk)
    dist = np.atleast_2d(dist)
    idx = np.atleast_2d(idx)
    w8 = 1.0 / np.maximum(dist, VSTEP * 0.25)
    gh = (w8 * signed[idx]).sum(1) / w8.sum(1)
    # 网格投影回图像检查 in_mask (组织mask内才填)
    base = origin[None, :] + gc[:, 0:1] * ax[None, :] + gc[:, 1:2] * ay[None, :]
    top = base + gh[:, None] * normal[None, :]
    zt = np.maximum(top[:, 2], 1e-6)
    ut = np.round(top[:, 0] * FX / zt + CX).astype(int)
    vt = np.round(top[:, 1] * FY / zt + CY).astype(int)
    inv = (zt > 0.05) & (ut >= 0) & (ut < W) & (vt >= 0) & (vt < H)
    in_mask = np.zeros(len(top), bool)
    in_mask[inv] = tissue_mask[vt[inv], ut[inv]]
    # 分层粒子: 每格从 r 到 h-r
    parts = []
    cols_h = gh[in_mask]
    for base_p, hh in zip(base[in_mask], cols_h):
        hh = float(hh)
        top_center = max(RADIUS, hh - RADIUS)
        layers = np.arange(RADIUS, top_center + VSTEP * 0.25, VSTEP)
        if len(layers) == 0:
            layers = np.array([RADIUS])
        parts.append(base_p[None, :] + layers[:, None] * normal[None, :])
    if not parts:
        return np.zeros((0, 3))
    pts = np.concatenate(parts, 0).astype(np.float32)
    if len(pts) > PMAX:
        idx2 = np.random.default_rng(0).choice(len(pts), PMAX, replace=False)
        pts = pts[idx2]
    return pts


def build_one(f, depth_mm, tissue_mask, ground_mask):
    """单帧构建, 平面外部传入(复用)"""
    depth_m = depth_mm / 1000.0
    tp, _ = backproject(depth_m, tissue_mask)
    if len(tp) < 10:
        return None
    tp_ds, _ = voxel_down(tp, None)
    if len(tp_ds) < 3:
        return None
    # 平面已在外部算好 → 此处直接用
    return tp_ds, depth_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=496)
    ap.add_argument("--end", type=int, default=1320)
    args = ap.parse_args()
    OUT_DIR = MVP / "grasp5_seq/bodies_fast"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 分割模型(常驻) ──
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    WEIGHTS = str(PROJ / "weights/sam2/sam2.1_hiera_large.pt")
    CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
    device = "cuda"
    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(device)
    predictor = SAM2ImagePredictor(build_sam2(CFG, WEIGHTS))

    # ── 首帧组织块(帧495校准: 绿块=组织) + 首帧平面(复用) ──
    ref_lm = np.load(MVP / "grasp5_seq/labelmap_000495_all.npy")
    ref_tis = ref_lm == 2
    plane495 = np.load(MVP / "tissue_body_grasp5_f495.npz")
    n0 = plane495["plane_n"].astype(np.float64)
    dp0 = float(plane495["plane_d"])
    plane0 = np.concatenate([n0, [dp0]])
    print(f"复用平面: n={n0.round(3)} d={dp0:.4f}")

    prev_tis = ref_tis
    t_start = time.time()
    for f in range(args.start, args.end):
        p_out = OUT_DIR / f"{f:06d}.npy"
        if p_out.exists():
            continue
        t0 = time.time()
        img = Image.open(MVP / f"grasp5_seq/rect_L/{f:06d}.jpg")
        rgb = np.array(img.convert("RGB"))
        # SAM2: 单提示词
        inputs = processor(images=img, text="surgical instrument. tissue. surface.",
                           return_tensors="pt").to(device)
        with torch.no_grad():
            out = gd(**inputs)
        res = processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.2, text_threshold=0.25,
            target_sizes=[img.size[::-1]])[0]
        boxes = res["boxes"].cpu().numpy()
        labels = res["labels"]
        keep = [(i, b) for i, b in enumerate(boxes)
                if labels[i] and b[2] - b[0] > 100 and b[3] - b[1] > 100]
        surf_masks = []
        inst_mask = np.zeros((H, W), bool)
        if keep:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(rgb)
                masks, _, _ = predictor.predict(
                    point_coords=None, point_labels=None,
                    box=np.array([b for _, b in keep]), multimask_output=False)
            masks = np.asarray(masks).reshape(len(keep), H, W)
            for (i, _), m2 in zip(keep, masks):
                m = m2 > 0
                if "surface" in labels[i]:
                    surf_masks.append(m)
                elif "instrument" in labels[i] or "tool" in labels[i]:
                    inst_mask |= m
        if not surf_masks:
            print(f"帧{f}: 无surface块", flush=True)
            continue
        # IoU 传播选组织块
        best_iou, tis = -1, None
        for m in surf_masks:
            iou = np.sum(m & prev_tis) / max(np.sum(m | prev_tis), 1)
            if iou > best_iou:
                best_iou, tis = iou, m
        # 台面块 = 组织之外的 surface 中与 prev 最不重叠的大块
        ground_surf = None
        for m in surf_masks:
            if m is tis:
                continue
            iou = np.sum(m & prev_tis) / max(np.sum(m | prev_tis), 1)
            if ground_surf is None or iou < best_neg:
                best_neg = iou
                ground_surf = m
        if ground_surf is None:
            # 退化: 全图几何台面(复用平面平坦区)
            ground_surf = np.ones((H, W), bool)
        # 台面 = 台面块 ∩ 距复用平面近
        depth_mm = np.load(MVP / f"grasp5_seq/depth_mm/{f:06d}.npy").astype(np.float32)
        us_all, vs_all = np.meshgrid(np.arange(W), np.arange(H))
        Z_all = depth_mm / 1000.0
        P_all = np.stack([(us_all - CX) * Z_all / FX, (vs_all - CY) * Z_all / FY, Z_all], 2)
        sdist = (P_all @ n0 + dp0) * 1000
        ground = (depth_mm > 20) & (np.abs(sdist) < 4) & (~tis)
        # 构建
        tp_ds, _ = build_one(f, depth_mm, tis, ground)
        if tp_ds is None or len(tp_ds) < 3:
            print(f"帧{f}: 表面点不足", flush=True)
            continue
        pts = fill_particles_fast(tp_ds, tis, plane0, K, depth_mm)
        np.save(p_out, pts.astype(np.float32))
        prev_tis = tis
        el = time.time() - t0
        print(f"帧{f}: 组织IoU={best_iou:.2f} 粒子{len(pts)} {el:.1f}s "
              f"({(time.time()-t_start)/(f-args.start+1):.1f}s/帧平均)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
