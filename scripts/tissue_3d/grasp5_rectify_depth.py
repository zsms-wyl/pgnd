#!/usr/bin/env python
"""grasp5 无标定立体校正 + iRAFT 深度（首帧）。

1. SIFT 匹配 → 基础矩阵 F → Hartley stereoRectifyUncalibrated → 校正对
2. iRAFT 视差 → 深度（fx 名义值 = SuPer 848x480 标定的 1080p 等比放大）
用法: python grasp5_rectify_depth.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJ = "/home/jwshan/hsieh_codes/wyl/pgnd_clean"
sys.path.insert(0, f"{PROJ}/third-party/RAFT-Stereo")
sys.path.insert(0, f"{PROJ}/third-party/RAFT-Stereo/core")
from raft_stereo import RAFTStereo
from utils.utils import InputPadder

MVP = Path(f"{PROJ}/experiments/log/mvp")
WEIGHTS = f"{PROJ}/weights/raft_stereo/iraftstereo_rvc.pth"
# SuPer ECM 标定 848x480: fx=864.96, 基线5mm → 1080p 等比: fx=864.96*1920/848≈1958.5
FX = 864.96 * 1920.0 / 848.0
B = 5.0
FXB = FX * B


def main():
    il = cv2.imread(str(MVP / "grasp5_f0000_left_raw.jpg"))
    ir = cv2.imread(str(MVP / "grasp5_f0000_right_raw.jpg"))
    gl = cv2.cvtColor(il, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)

    # 1) SIFT + F + Hartley 校正
    sift = cv2.SIFT_create(nfeatures=12000)
    kp1, des1 = sift.detectAndCompute(gl, None)
    kp2, des2 = sift.detectAndCompute(gr, None)
    bf = cv2.BFMatcher()
    good = [m for m, n in bf.knnMatch(des1, des2, k=2) if m.distance < 0.75 * n.distance]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.999)
    pts1 = pts1[mask.ravel() == 1]
    pts2 = pts2[mask.ravel() == 1]
    print(f"F矩阵内点 {len(pts1)}")
    h, w = gl.shape
    ret, H1, H2 = cv2.stereoRectifyUncalibrated(pts1, pts2, F, (w, h))
    print(f"rectify {ret}  H1={H1.round(3).tolist()}")
    rect_l = cv2.warpPerspective(il, H1, (w, h))
    rect_r = cv2.warpPerspective(ir, H2, (w, h))
    cv2.imwrite(str(MVP / "grasp5_f0000_left_rect.jpg"), rect_l, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(MVP / "grasp5_f0000_right_rect.jpg"), rect_r, [cv2.IMWRITE_JPEG_QUALITY, 95])
    # 校正质量检查
    kp1r, des1r = sift.detectAndCompute(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY), None)
    kp2r, des2r = sift.detectAndCompute(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY), None)
    goodr = [m for m, n in bf.knnMatch(des1r, des2r, k=2) if m.distance < 0.75 * n.distance]
    dyr = np.array([kp2r[m.trainIdx].pt[1] - kp1r[m.queryIdx].pt[1] for m in goodr])
    print(f"校正后 y差 P50={np.median(dyr):+.2f}px")

    # 2) iRAFT 深度
    m_args = argparse_namespace()
    model = RAFTStereo(m_args).cuda().eval()
    st = torch.load(WEIGHTS, map_location="cuda")
    model.load_state_dict({k.replace("module.", ""): v for k, v in st.items()}, strict=True)
    a = torch.from_numpy(rect_l).permute(2, 0, 1).float()[None].cuda()
    b = torch.from_numpy(rect_r).permute(2, 0, 1).float()[None].cuda()
    p = InputPadder(a.shape, divis_by=32)
    a, b = p.pad(a, b)
    with torch.no_grad():
        _, flow = model(a, b, iters=32, test_mode=True)
    disp = -p.unpad(flow).squeeze().cpu().numpy()
    depth_mm = np.where(disp > 0.5, FXB / disp, 0).astype(np.float32)
    np.save(MVP / "grasp5_f0000_depth_mm.npy", depth_mm)
    print(f"深度有效 {np.mean(depth_mm > 0) * 100:.1f}%  P50={np.percentile(depth_mm[depth_mm>0], 50):.0f}mm")


def argparse_namespace():
    import argparse
    return argparse.Namespace(
        mixed_precision=False, hidden_dims=[128, 128, 128], corr_implementation="reg",
        shared_backbone=False, corr_levels=4, corr_radius=4, n_downsample=2,
        context_norm="instance", slow_fast_gru=False, n_gru_layers=3,
    )


if __name__ == "__main__":
    main()
