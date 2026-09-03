#!/usr/bin/env python
"""grasp5 官方校正帧: SAM2 多区域分割+染色编号 (供用户标注语义)

策略: 多个提示词 + SAM2 图分割, 得到若干候选区域, 叠加非重叠部分,
每个连通域独立染色编号输出.

用法: CUDA_VISIBLE_DEVICES=4 python grasp5_official_sam2_multilabel.py
"""
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

MVP = "/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp"
WEIGHTS = "/home/jwshan/hsieh_codes/wyl/pgnd_clean/weights/sam2/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def main():
    img = Image.open(f"{MVP}/grasp5_f0000_left_officialrect.jpg")
    rgb = np.array(img.convert("RGB"))
    device = "cuda"

    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(device)
    predictor = SAM2ImagePredictor(build_sam2(CFG, WEIGHTS))

    prompts = [
        "surgical instrument. tissue. surface.",
        "meat. tissue. instrument.",
        "tool. gripper. tissue.",
    ]
    all_masks = []  # (label, mask)
    for txt in prompts:
        inputs = processor(images=img, text=txt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = gd(**inputs)
        res = processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.2, text_threshold=0.25,
            target_sizes=[img.size[::-1]])[0]
        boxes = res["boxes"].cpu().numpy()
        labels = res["labels"]
        keep = [(i, b) for i, b in enumerate(boxes) if labels[i] and b[2]-b[0] > 100 and b[3]-b[1] > 100]
        if not keep:
            print(f'"{txt}": 无框')
            continue
        box_arr = np.array([b for _, b in keep])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(rgb)
            masks, _, _ = predictor.predict(point_coords=None, point_labels=None,
                                            box=box_arr, multimask_output=False)
        for (i, _), m in zip(keep, masks):
            label = labels[i]
            all_masks.append((label, (m[0] > 0)))
            print(f'"{txt}" → {label}: {np.sum(m[0] > 0)}px')
    if not all_masks:
        print("无任何分割结果"); return

    # 从大到小合并不重叠区域 (后加的若与已有重叠>80%则跳过)
    selected = []
    for label, m in all_masks:
        overlap_ok = True
        for _, sm in selected:
            inter = np.sum(m & sm)
            if sm.sum() > 0 and inter / sm.sum() > 0.8:
                overlap_ok = False
                break
        if overlap_ok:
            selected.append((label, m))
    print(f"选中 {len(selected)} 个不重叠区域")

    labels_map = np.zeros(rgb.shape[:2], np.uint8)
    names = {}
    for k, (label, m) in enumerate(selected):
        labels_map[m] = k + 1
        names[k + 1] = label
    # 未覆盖 = 背景区
    names[0] = "未覆盖/背景"

    def color_of(i):
        return [(0, 0, 0), (0, 0, 255), (0, 200, 255), (255, 0, 255),
                (0, 255, 0), (255, 255, 0), (0, 128, 255), (200, 255, 100),
                (100, 100, 255), (255, 100, 100)][i % 10]

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ov = bgr.copy().astype(np.float32)
    for lab_id, nm in names.items():
        if lab_id == 0:
            continue
        col = color_of(lab_id)
        m = labels_map == lab_id
        ov[m] = ov[m] * 0.35 + np.array(col, np.float32) * 0.65
    ov = ov.astype(np.uint8)
    side = np.concatenate([bgr, ov], 1)
    legend = np.full((30 * (len(names) // 2 + 1), 3840, 3), 20, np.uint8)
    for k, (lab_id, nm) in enumerate(sorted(names.items())):
        col = color_of(lab_id)
        row = k // 2
        x0 = 20 + (k % 2) * 1920
        if lab_id != 0:
            cv2.rectangle(legend, (x0, 8 + row * 28), (x0 + 22, 26 + row * 28), col, -1)
        cv2.putText(legend, f'编号{lab_id}: {nm}', (x0 + 30, 26 + row * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    out = np.concatenate([side, legend], 0)
    p = f"{MVP}/video/grasp5_official_segments.jpg"
    cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"saved {p}")


if __name__ == "__main__":
    main()
