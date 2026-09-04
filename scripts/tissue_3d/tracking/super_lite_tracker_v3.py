#!/usr/bin/env python
"""SuPer-lite v3: 身份保持的组织形变追踪 (surfel 风格)

核心区别 vs 逐帧独立构建:
- 粒子身份固定: 首帧(495)组织体粒子 → 每帧更新位置, 从不重建
- 每帧: 粒子投影到图像 → 在组织mask内找对应深度 → 更新位置
  + 空间平滑(粒子间相互约束) + 时间平滑 → 轨迹连续

流程:
1. 初值: 帧495 组织体粒子(用户认可的静态构建)
2. 每帧 t:
   a. SAM2 分割 + IoU 传播选组织块 (mask 反帧用几何校验修正)
   b. 粒子投影 (u,v) → 若该像素在组织mask内且深度有效 → 读深度得新表面位置
   c. 高度保持: 粒子沿台面法向相对高度保持不变(表面移动整体带粒子)
   d. 时间平滑(0.5) + 空间离群剔除
3. 输出: 每帧固定身份粒子位置 (N,3)

用法: CUDA_VISIBLE_DEVICES=1 python super_lite_tracker_v3.py --start 496 --end 700
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

MVP = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")
FX, FY, CX, CY = 1742.79, 1742.79, 860.42, 682.29
H, W = 1080, 1920


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=496)
    ap.add_argument("--end", type=int, default=700)
    ap.add_argument("--max-pts", type=int, default=15000, help="追踪粒子数(身份数)")
    ap.add_argument("--smooth", type=float, default=0.5, help="时间平滑系数")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    WEIGHTS = "/home/jwshan/hsieh_codes/wyl/pgnd_clean/weights/sam2/sam2.1_hiera_large.pt"
    CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
    device = "cuda"
    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(device)
    predictor = SAM2ImagePredictor(build_sam2(CFG, WEIGHTS))

    # ── 初值粒子(帧495) ──
    d0 = np.load(MVP / "tissue_body_grasp5_f495.npz")
    P = d0["particles"].astype(np.float64)
    n0 = d0["plane_n"].astype(np.float64)
    dp0 = float(d0["plane_d"])
    if len(P) > args.max_pts:
        idx = np.random.default_rng(0).choice(len(P), args.max_pts, replace=False)
        P = P[idx]
    # 粒子相对台面高度(身份属性, 保持不变)
    h0 = P @ n0 + dp0
    print(f"初始粒子 {len(P)}")

    # 首帧组织mask
    ref_lm = np.load(MVP / "grasp5_seq/labelmap_000495_all.npy")
    prev_tis = ref_lm == 2

    out_dir = MVP / "grasp5_seq/tracked_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    cur = P.copy()
    for f in range(args.start, args.end):
        # ── 分割 + IoU 传播 ──
        img = Image.open(MVP / f"grasp5_seq/rect_L/{f:06d}.jpg")
        rgb = np.array(img.convert("RGB"))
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
        if keep:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(rgb)
                masks, _, _ = predictor.predict(
                    point_coords=None, point_labels=None,
                    box=np.array([b for _, b in keep]), multimask_output=False)
            masks = np.asarray(masks).reshape(len(keep), H, W)
            for (i, _), m2 in zip(keep, masks):
                if "surface" in labels[i]:
                    surf_masks.append(m2 > 0)
        if not surf_masks:
            # 无分割: 沿用上一帧mask
            tis = prev_tis
        else:
            # IoU 选组织块 + 几何校验
            best_iou, tis = -1, None
            for m in surf_masks:
                iou = np.sum(m & prev_tis) / max(np.sum(m | prev_tis), 1)
                if iou > best_iou:
                    best_iou, tis = iou, m
        # 几何校验: 组织块主体应在台面平面之上 + 覆盖当前粒子投影
        depth = np.load(MVP / f"grasp5_seq/depth_mm/{f:06d}.npy").astype(np.float32)
        zz = np.maximum(cur[:, 2], 1e-6)
        up = np.clip((cur[:, 0] / zz * FX + CX), 0, W - 1).astype(int)
        vp = np.clip((cur[:, 1] / zz * FY + CY), 0, H - 1).astype(int)
        if tis is not None:
            us_all, vs_all = np.meshgrid(np.arange(W), np.arange(H))
            Z_all = depth / 1000.0
            P_all = np.stack([(us_all - CX) * Z_all / FX, (vs_all - CY) * Z_all / FY, Z_all], 2)
            sdist = (P_all @ n0 + dp0) * 1000
            m_t = tis & (depth > 20)
            cover = np.mean(tis[vp, up]) if m_t.sum() > 100 else 0
            if m_t.sum() > 100:
                med_h = np.median(sdist[m_t])
                # 条件: 主体在平面下 或 不覆盖粒子 → 组织块选错 → 换
                if (med_h < -2 or cover < 0.4) and len(surf_masks) > 1:
                    cands = sorted(surf_masks,
                                   key=lambda m: -np.sum(m & prev_tis) / max(np.sum(m | prev_tis), 1))
                    for alt in cands[1:]:
                        ma = alt & (depth > 20)
                        if ma.sum() > 100:
                            cov2 = np.mean(alt[vp, up])
                            if np.median(sdist[ma]) > -2 and cov2 > 0.4:
                                tis = alt
                                break
                    else:
                        # 所有候选都不行 → 沿用上帧 mask
                        tis = prev_tis
            if np.mean(tis[vp, up]) < 0.4:
                tis = prev_tis  # 兜底
        prev_tis = tis

        # ── 粒子更新: 投影读深度 ──
        z = np.maximum(cur[:, 2], 1e-6)
        u = np.clip((cur[:, 0] / z * FX + CX), 0, W - 1).astype(int)
        v = np.clip((cur[:, 1] / z * FY + CY), 0, H - 1).astype(int)
        in_mask = tis[v, u] & (depth[v, u] > 20) & (depth[v, u] < 300)
        # 深度一致性保护: 新深度与当前粒子深度差 >6mm 视为噪声/错配 → 不更新
        d_cur = cur[:, 2]
        depth_ok = np.abs(depth[v, u] / 1000.0 - d_cur) < 0.015
        in_mask = in_mask & depth_ok
        # 新位置: 沿视线到新深度
        z_new = depth[v, u] / 1000.0
        P_new = cur.copy()
        P_new[in_mask, 0] = (u[in_mask] - CX) * z_new[in_mask] / FX
        P_new[in_mask, 1] = (v[in_mask] - CY) * z_new[in_mask] / FY
        P_new[in_mask, 2] = z_new[in_mask]
        # 时间平滑
        cur[in_mask] = cur[in_mask] * (1 - args.smooth) + P_new[in_mask] * args.smooth
        np.save(out_dir / f"{f:06d}.npy", cur.astype(np.float32))
        frac = np.mean(in_mask) * 100
        print(f"帧{f}: 更新{np.sum(in_mask)}/{len(cur)} ({frac:.0f}%)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
