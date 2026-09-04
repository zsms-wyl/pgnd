#!/usr/bin/env python
"""grasp5 抓取段每帧 SAM2 组织分割 (官方校正图, 后台批处理)

输出: mvp/grasp5_seq/mask_tissue/<f>.png
用法: CUDA_VISIBLE_DEVICES=4 python grasp5_seq_sam2.py --start 495 --end 1320
"""
import argparse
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
WEIGHTS = "/home/jwshan/hsieh_codes/wyl/pgnd_clean/weights/sam2/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
TEXT = "surgical instrument. tissue. surface."


def pick_gpu():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout
    free = sorted([(int(l.split(",")[0]), int(l.split(",")[1])) for l in out.strip().splitlines()],
                  key=lambda t: -t[1])
    return free[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=495)
    ap.add_argument("--end", type=int, default=1320)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu if args.gpu is not None else pick_gpu())

    device = "cuda"
    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(device)
    predictor = SAM2ImagePredictor(build_sam2(CFG, WEIGHTS))

    out_dir = MVP / "grasp5_seq/mask_tissue"
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in range(args.start, args.end):
        p_out = out_dir / f"{f:06d}.png"
        if p_out.exists():
            continue
        img = Image.open(MVP / f"grasp5_seq/rect_L/{f:06d}.jpg")
        rgb = np.array(img.convert("RGB"))
        inputs = processor(images=img, text=TEXT, return_tensors="pt").to(device)
        with torch.no_grad():
            out = gd(**inputs)
        res = processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.2, text_threshold=0.25,
            target_sizes=[img.size[::-1]])[0]
        boxes = res["boxes"].cpu().numpy()
        labels = res["labels"]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(rgb)
            masks, _, _ = predictor.predict(point_coords=None, point_labels=None,
                                            box=boxes, multimask_output=False)
        # 组织 = 最大 surface
        best = None
        best_size = -1
        for i, (lb, m) in enumerate(zip(labels, masks)):
            if "surface" not in lb:
                continue
            if m[0].sum() > best_size:
                best_size = int(m[0].sum())
                best = (m[0] > 0)
        if best is None:
            print(f"帧{f}: 无组织", flush=True)
            continue
        cv2.imwrite(str(p_out), best.astype(np.uint8) * 255)
        if f % 50 == 0:
            print(f"{f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
