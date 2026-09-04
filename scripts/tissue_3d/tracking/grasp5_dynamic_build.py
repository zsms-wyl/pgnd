#!/usr/bin/env python
"""grasp5 抓取段逐帧组织体构建 (帧495语义传播 + 同学管线同参数)

每帧:
1. SAM2 多提示词分割 → surface 块们 + instrument 块
2. 语义传播: 与上一帧组织块的 IoU 判定当前帧组织块
   (首帧组织块 = 帧495用户校准的绿块)
3. 台面: 另一块 surface(背景台面) ∩ 平坦
4. 深度: 官方校正 iRAFT (已预计算 grasp5_seq/depth_mm)
5. 同学管线构建 → 组织体粒子

输出: mvp/grasp5_seq/bodies/<f>.npy (每帧组织体粒子世界系)
用法: CUDA_VISIBLE_DEVICES=4 python grasp5_dynamic_build.py --start 496 --end 600
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

MVP = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")
IN = MVP / "classmate_inputs_grasp5"
OUT_DIR = MVP / "grasp5_seq/bodies"
WEIGHTS = "/home/jwshan/hsieh_codes/wyl/pgnd_clean/weights/sam2/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
BUILD = "/home/jwshan/hsieh_codes/wyl/pgnd_clean/build_super_bodies_from_first_frame(1).py"
FX, FY, CX, CY = 1742.79, 1742.79, 860.42, 682.29
H, W = 1080, 1920
PROMPTS = ["surgical instrument. tissue. surface.",
           "meat. tissue. instrument.",
           "tool. gripper. tissue."]


def pick_gpu():
    import os
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return 0  # torch 内 index 已按可见设备重排
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout
    free = sorted([(int(l.split(",")[0]), int(l.split(",")[1])) for l in out.strip().splitlines()],
                  key=lambda t: -t[1])
    return free[0][0]


def segment(predictor, processor, gd, img, device):
    """返回 (blocks, labels): blocks 为不重叠的 mask 列表"""
    rgb = np.array(img.convert("RGB"))
    all_masks = []
    for txt in PROMPTS:
        inputs = processor(images=img, text=txt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = gd(**inputs)
        res = processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.2, text_threshold=0.25,
            target_sizes=[img.size[::-1]])[0]
        boxes = res["boxes"].cpu().numpy()
        labels = res["labels"]
        keep = [(i, b) for i, b in enumerate(boxes)
                if labels[i] and b[2] - b[0] > 100 and b[3] - b[1] > 100]
        if not keep:
            continue
        box_arr = np.array([b for _, b in keep])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(rgb)
            masks, _, _ = predictor.predict(point_coords=None, point_labels=None,
                                            box=box_arr, multimask_output=False)
        masks = np.asarray(masks).reshape(len(keep), H, W)
        for (i, _), m2 in zip(keep, masks):
            all_masks.append((labels[i], m2 > 0))
    # 去重叠(保留先出现的)
    selected = []
    for label, m in all_masks:
        ok = True
        for _, sm in selected:
            inter = np.sum(m & sm)
            if sm.sum() > 0 and inter / sm.sum() > 0.8:
                ok = False
                break
        if ok:
            selected.append((label, m))
    return selected


def fit_plane_and_flatness(depth, exclude_mask):
    """主导平面 IRLS + 返回 dist 图"""
    m_all = (depth > 20) & (depth < 300) & (~exclude_mask)
    vs, us = np.where(m_all)
    Z = depth[vs, us] / 1000.0
    A = np.stack([(us - CX) / FX, (vs - CY) / FY, np.ones_like(us)], 1)
    b = 1.0 / np.maximum(Z, 1e-6)
    w = np.ones(len(Z))
    for _ in range(30):
        beta, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        r = b - A @ beta
        mad = np.median(np.abs(r - np.median(r)))
        sigma = 1.4826 * mad if mad > 1e-12 else 1e-6
        k = 1.345 * sigma
        w = np.where(np.abs(r) <= k, 1.0, k / np.abs(r))
    plane = np.array([beta[0], beta[1], beta[2], -1.0])
    nn = plane[:3] / np.linalg.norm(plane[:3])
    dd = plane[3] / np.linalg.norm(plane[:3])
    us_all, vs_all = np.meshgrid(np.arange(W), np.arange(H))
    Z_all = depth / 1000.0
    P_all = np.stack([(us_all - CX) * Z_all / FX, (vs_all - CY) * Z_all / FY, Z_all], 2)
    dist = np.abs(P_all @ nn + dd)
    return nn, dd, dist


def build_body(f, tis_mask, ground_mask, depth):
    """调用同学管线构建组织体, 返回粒子 (N,3) 世界系"""
    cv2.imwrite(str(IN / "tissue_mask.png"), tis_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(IN / "ground_mask.png"), ground_mask.astype(np.uint8) * 255)
    np.save(IN / "depth_m.npy", (depth / 1000.0).astype(np.float32))
    json.dump({"K_left_rect": [[FX, 0, CX], [0, FY, CY], [0, 0, 1]]},
              open(IN / "calib.json", "w"))
    out_dir = MVP / "classmate_out_grasp5_dyn"
    subprocess.run(
        ["python", BUILD,
         "--image", str(MVP / f"grasp5_seq/rect_L/{f:06d}.jpg"),
         "--depth", str(IN / "depth_m.npy"),
         "--tissue-mask", str(IN / "tissue_mask.png"),
         "--ground-mask", str(IN / "ground_mask.png"),
         "--calib", str(IN / "calib.json"),
         "--output-dir", str(out_dir),
         "--particle-radius", "0.0005",
         "--tissue-thickness", "0.02",
         "--minimum-tissue-thickness", "0.0008",
         "--height-smoothing-sigma", "1.0",
         "--max-particles", "500000",
         "--max-tissue-gaussians", "2000",
         "--skip-gaussian-training"],
        capture_output=True, text=True,
        env={"PYTHONPATH": "/home/jwshan/hsieh_codes/wyl/pgnd_clean/classmate_deps",
             "PATH": "/usr/bin:/bin:/home/jwshan/miniconda3/envs/pgnd/bin",
             "HOME": "/home/jwshan"})
    try:
        d = json.load(open(out_dir / "tissue.json"))
        X = np.array(d["X_WB"])
        means = np.array(d["particles"]["means"])
        P = np.concatenate([means, np.ones((len(means), 1))], 1) @ X.T
        return P[:, :3].astype(np.float32)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=496)
    ap.add_argument("--end", type=int, default=600)
    ap.add_argument("--ref-frame", type=int, default=495)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    torch.cuda.set_device(pick_gpu())
    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(device)
    predictor = SAM2ImagePredictor(build_sam2(CFG, WEIGHTS))

    # 首帧组织块(帧495用户校准: 绿块 = 块2)
    ref_lm = np.load(MVP / f"grasp5_seq/labelmap_{args.ref_frame:06d}_all.npy")
    ref_tis = ref_lm == 2

    prev_tis = ref_tis
    for f in range(args.start, args.end):
        if (OUT_DIR / f"{f:06d}.npy").exists():
            continue
        img = Image.open(MVP / f"grasp5_seq/rect_L/{f:06d}.jpg")
        blocks = segment(predictor, processor, gd, img, device)
        # 分 surface 块与 instrument
        surf_blocks = [(lb, m) for lb, m in blocks if "surface" in lb]
        inst_blocks = [(lb, m) for lb, m in blocks if "instrument" in lb or "tool" in lb]
        if len(surf_blocks) < 1:
            print(f"帧{f}: 无 surface 块", flush=True)
            continue
        # 语义传播: IoU 最大者为组织块
        best_iou, best_m = -1, None
        for _, m in surf_blocks:
            iou = np.sum(m & prev_tis) / max(np.sum(m | prev_tis), 1)
            if iou > best_iou:
                best_iou, best_m = iou, m
        tis = best_m
        # 台面块 = surface 中与组织 IoU 最小的大块
        ground_surf = None
        best_neg = 1e9
        for _, m in surf_blocks:
            if m is tis:
                continue
            iou = np.sum(m & prev_tis) / max(np.sum(m | prev_tis), 1)
            if iou < best_neg and m.sum() > 50000:
                best_neg, ground_surf = iou, m
        tool = np.zeros((H, W), bool)
        for _, m in inst_blocks:
            tool |= m
        if ground_surf is None:
            print(f"帧{f}: 无台面块", flush=True)
            continue
        # 台面∩平坦
        depth = np.load(MVP / f"grasp5_seq/depth_mm/{f:06d}.npy").astype(np.float32)
        nn, dd, dist = fit_plane_and_flatness(depth, tis | tool)
        ground = ground_surf & (depth > 20) & (dist < 0.004)
        print(f"帧{f}: 组织块IoU={best_iou:.2f} 组织{tis.sum()}px 台面{ground.sum()}px", flush=True)
        # 组织mask内深度过滤(远场垃圾): 保持与帧0一致(depth_m直接存, 靠管线管)
        P = build_body(f, tis, ground, depth)
        if P is None:
            print(f"帧{f}: 构建失败", flush=True)
            continue
        np.save(OUT_DIR / f"{f:06d}.npy", P)
        prev_tis = tis
        print(f"帧{f}: 粒子{len(P)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
