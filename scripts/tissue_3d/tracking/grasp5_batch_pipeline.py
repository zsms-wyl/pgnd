#!/usr/bin/env python
"""grasp5 抓取段批量管线: 官方标定校正 + iRAFT 深度 (帧范围可配)

用法: CUDA_VISIBLE_DEVICES=<gpu> python grasp5_batch_pipeline.py --start 495 --end 1320
输出: experiments/log/mvp/grasp5_seq/rect_L/<f>.jpg, depth_mm/<f>.npy
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJ = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean")
sys.path.insert(0, str(PROJ / "third-party/RAFT-Stereo"))
sys.path.insert(0, str(PROJ / "third-party/RAFT-Stereo/core"))
from raft_stereo import RAFTStereo  # noqa
from utils.utils import InputPadder  # noqa

RGB_DIR = PROJ / "experiments/log/data/grasp5_processed/episode_0000/camera_0/rgb"
RGB1_DIR = PROJ / "experiments/log/data/grasp5_processed/episode_0000/camera_1/rgb"
OUT = PROJ / "experiments/log/mvp/grasp5_seq"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=495)
    ap.add_argument("--end", type=int, default=1320)
    args = ap.parse_args()

    # 标定 (OpenCV %YAML 格式, 用 FileStorage 解析)
    fs = cv2.FileStorage(str(PROJ / "cam_calib/camera_matrices.yaml"), cv2.FILE_STORAGE_READ)
    K1 = fs.getNode("K1").mat()
    K2 = fs.getNode("K2").mat()
    D1 = fs.getNode("D1").mat().ravel()
    D2 = fs.getNode("D2").mat().ravel()
    R = fs.getNode("R").mat()
    tn = fs.getNode("T")
    T = np.array([tn.at(0).real(), tn.at(1).real(), tn.at(2).real()])
    fs.release()
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, (1920, 1080), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (1920, 1080), cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (1920, 1080), cv2.CV_32FC1)
    fxB = -P2[0, 3]

    # 模型
    m_args = argparse.Namespace(
        mixed_precision=False, hidden_dims=[128, 128, 128], corr_implementation='reg',
        shared_backbone=False, corr_levels=4, corr_radius=4, n_downsample=2,
        context_norm='instance', slow_fast_gru=False, n_gru_layers=3)
    model = RAFTStereo(m_args).cuda().eval()
    st = torch.load(PROJ / "weights/raft_stereo/iraftstereo_rvc.pth", map_location="cuda")
    model.load_state_dict({k.replace('module.', ''): v for k, v in st.items()}, strict=True)

    (OUT / "rect_L").mkdir(parents=True, exist_ok=True)
    (OUT / "depth_mm").mkdir(parents=True, exist_ok=True)
    for f in range(args.start, args.end):
        il = cv2.imread(str(RGB_DIR / f"{f:06d}.jpg"))
        ir = cv2.imread(str(RGB1_DIR / f"{f:06d}.jpg"))
        if il is None or ir is None:
            print(f"帧{f} 缺失, 跳过"); continue
        rl = cv2.remap(il, m1x, m1y, cv2.INTER_LINEAR)
        rr = cv2.remap(ir, m2x, m2y, cv2.INTER_LINEAR)
        cv2.imwrite(str(OUT / "rect_L" / f"{f:06d}.jpg"), rl, [cv2.IMWRITE_JPEG_QUALITY, 95])
        a = torch.from_numpy(rl).permute(2, 0, 1).float()[None].cuda()
        b = torch.from_numpy(rr).permute(2, 0, 1).float()[None].cuda()
        p = InputPadder(a.shape, divis_by=32)
        a, b = p.pad(a, b)
        with torch.no_grad():
            _, flow = model(a, b, iters=32, test_mode=True)
        disp = -p.unpad(flow).squeeze().cpu().numpy()
        depth = np.where(disp > 0.5, fxB / disp, 0).astype(np.float32)
        np.save(OUT / "depth_mm" / f"{f:06d}.npy", depth)
        if f % 50 == 0:
            print(f"{f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
