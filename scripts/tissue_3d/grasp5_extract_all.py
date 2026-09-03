#!/usr/bin/env python
"""grasp5.bag 全量提取 → grasp5_processed PGND 布局。

输出: grasp5_processed/episode_0000/
  camera_0/rgb/000000.jpg ...  (左目 1920x1080)
  camera_1/rgb/000000.jpg ...  (右目, 按时间戳配对)
  timestamps.txt               (左目帧时间戳)
  robot/joint_states.npz       (PSM1 关节状态)

用法: python grasp5_extract_all.py
"""
import struct
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader

PROJ = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean")
BAG = PROJ / "experiments/log/data/grasp5.bag"
OUT = PROJ / "experiments/log/data/grasp5_processed/episode_0000"


def parse_image(data: bytes):
    o = 12
    l = struct.unpack_from('<I', data, o)[0]
    o += 4
    if l > 0:
        o += l
    o += 8
    l = struct.unpack_from('<I', data, o)[0]
    o += 4 + l + 1
    step = struct.unpack_from('<I', data, o)[0]
    o += 4
    dl = struct.unpack_from('<I', data, o)[0]
    o += 4
    return np.frombuffer(data[o:o + dl], np.uint8).reshape(dl // step, step // 3, 3)


def main():
    (OUT / "camera_0/rgb").mkdir(parents=True, exist_ok=True)
    (OUT / "camera_1/rgb").mkdir(parents=True, exist_ok=True)
    (OUT / "robot").mkdir(parents=True, exist_ok=True)

    with Reader(BAG) as reader:
        cons = {c.topic: c for c in reader.connections}
        # 第一遍: 收右图
        print("收集右图...", flush=True)
        right_msgs = {}
        for conn, ts, raw in reader.messages(connections=[cons['/stereo/slave/right/image']]):
            right_msgs[ts / 1e9] = bytes(raw)
        right_ts = np.array(sorted(right_msgs.keys()))
        print(f"右图 {len(right_ts)} 张", flush=True)

        # 第二遍: 左图提取 + 配对
        print("提取左图 + 配对...", flush=True)
        stamps = []
        saved = 0
        for conn, ts, raw in reader.messages(connections=[cons['/stereo/slave/left/image']]):
            t = ts / 1e9
            j = np.argmin(np.abs(right_ts - t))
            if abs(right_ts[j] - t) > 0.05:
                continue
            left = parse_image(bytes(raw))
            right = parse_image(right_msgs[right_ts[j]])
            cv2.imwrite(str(OUT / f"camera_0/rgb/{saved:06d}.jpg"), left, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(OUT / f"camera_1/rgb/{saved:06d}.jpg"), right, [cv2.IMWRITE_JPEG_QUALITY, 95])
            stamps.append(t)
            saved += 1
            if saved % 400 == 0:
                print(f"  {saved} 帧", flush=True)
        (OUT / "timestamps.txt").write_text("\n".join(f"{t:.6f}" for t in stamps))
        print(f"完成 {saved} 帧", flush=True)

        # 关节状态
        print("提取关节状态...", flush=True)
        jts, jpos = [], []
        for conn, ts, raw in reader.messages(connections=[cons['/dvrk/PSM1/slave/state_joint_current']]):
            jts.append(ts / 1e9)
            jpos.append(np.frombuffer(raw, np.float64, count=6))
        if jts:
            np.savez(OUT / "robot/joint_states.npz",
                     t=np.array(jts), position=np.array(jpos))
            print(f"关节状态 {len(jts)} 条", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
