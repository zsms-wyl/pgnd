#!/usr/bin/env python
"""grasp5 帧0 单帧 SAM2+GroundingDINO 分割（分对象: mask_tissue / mask_tool）。

用法: CUDA_VISIBLE_DEVICES=4 python grasp5_single_sam2.py
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

MVP = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")
WEIGHTS = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/weights/sam2/sam2.1_hiera_large.pt")
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
TEXT = "surgical instrument. pink surface."


def main():
    image = Image.open(MVP / "grasp5_f0000_left_officialrect.jpg")
    rgb = np.array(image.convert("RGB"))

    device = "cuda"
    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    grounding = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(device)
    inputs = processor(images=image, text=TEXT, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = grounding(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=0.25, text_threshold=0.3,
        target_sizes=[image.size[::-1]])
    boxes = results[0]["boxes"].cpu().numpy()
    labels = results[0]["labels"]
    print(f"检测到 {len(boxes)} 个对象: {labels}")
    print(boxes)

    predictor = SAM2ImagePredictor(build_sam2(CFG, str(WEIGHTS)))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(
            point_coords=None, point_labels=None, box=boxes, multimask_output=False)
    if masks.ndim == 2:
        masks = masks[None]
    tissue = np.zeros(rgb.shape[:2], np.uint8)
    tool = np.zeros(rgb.shape[:2], np.uint8)
    for i, label in enumerate(labels):
        if "instrument" in label:
            tool |= (masks[i] > 0).astype(np.uint8)[0]
        else:
            tissue |= (masks[i] > 0).astype(np.uint8)[0]
    cv2.imwrite(str(MVP / "grasp5_f0000_mask_tissue.png"), tissue * 255)
    cv2.imwrite(str(MVP / "grasp5_f0000_mask_tool.png"), tool * 255)
    print(f"tissue {np.mean(tissue>0)*100:.1f}%  tool {np.mean(tool>0)*100:.1f}%")


if __name__ == "__main__":
    main()
