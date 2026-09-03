# PGND × CRCD 手术内窥镜数据适配 — 周进度汇报

> 日期：2026-05-21 | 报告人：fqy

---

## 一、项目概述

评估 PGND（Particle-Gaussian Neural Dynamics）重建管线在 CRCD 手术内窥镜数据上的实用潜力。核心任务：将 CRCD 立体内窥镜数据适配为 PGND 兼容格式，验证全链路可行性。

### 技术路线：Scheme A（单相机 RGBD）

CRCD 提供立体内窥镜（左右相机对），**不**强行适配 PGND 原始 4 相机设定：
- 使用左相机作为主视角
- 立体匹配生成深度图
- 输出单路 RGBD 流（848×480）
- 外参设为单位矩阵（单相机无多相机配准需求）

---

## 二、已完成工作总览

### 2.1 数据管线（Pipeline）

| 模块 | 文件 | 完成内容 |
|------|------|----------|
| CRCD 下载 | `pipeline/download_crcd_hf.py` | HF snapshot 部分下载，支持 `--include` 按组筛选 |
| Parquet 读取 | `pipeline/core.py` → `ParquetReader` | 解码 frame_left/frame_right JPEG 字节流 |
| 标定加载 | `pipeline/core.py` → `CalibrationLoader` | 从 `cam_calib/*.pkl` 读取真实 CRCD 左相机内参，适配分辨率缩放 |
| 立体深度 | `pipeline/core.py` → `DepthGenerator` | SGBM 立体匹配 + CLAHE 增强，输出 uint16 mm 深度 |
| 管线主程序 | `pipeline/run_pipeline.py` | Scheme A 端到端转换，移除 4 相机假设 |
| 配置 | `pipeline/config.yaml` / `config_mini.yaml` | 全量 A1 / 300 帧 mini 测试 |

**产出：**
- `CRCD_ABC_processed/` — A_1 全量 10726 帧 RGBD（uint16 mm 深度）
- `CRCD_A1_mini_processed/` — A_1 300 帧测试子集

### 2.2 后处理管线（Postprocess）

| 阶段 | 状态 | 全量 A_1 输出 |
|------|------|---------------|
| `match_timestamps` | ✅ | 10000 帧 |
| `run_sam2` | ✅ | 10000 mask, 9995 depth_mask |
| `get_tracking` | ✅ | 9995 vel (CoTracker) |
| `get_pcd` | ✅ | 8332 pcd_clean (threshold≥1000点) |
| `get_sub_episodes` | ✅ | 134 sub_episodes |

**修复的关键 Bug：**
- 深度图双重除以 1000（`postprocess.py` line 777）
- PCD 点云过少导致 NearestNeighbors crash（增加 `pts.shape[0] < 20 → continue`）
- `batch_size >= 2` 限制、`n_particles` 从 2000 降至 1000
- 延迟导入重依赖（SAM2/CoTracker/GroundingDINO），允许独立运行 match_timestamps

### 2.3 训练管线

| 项目 | 状态 | 说明 |
|------|------|------|
| CRCD_mini 训练 | ✅ 跑通 | 2 集训练，1 集验证，200 iter |
| 数据加载 | ✅ | RealTeleopBatchDataset 正常 |
| loss 收敛 | ✅ | loss_x 正常计算和下降 |

### 2.4 评估与可视化（Eval + GS Rendering）⭐ 本周重点

**修复了 6 个关键 Bug：**

| Bug | 文件 | 修复 |
|-----|------|------|
| 路径拼接错误 | `gs.py` L321, L398; `eval.py` L94 | `log_root/source_data_dir` 路径层级修正 |
| z_threshold=0.2 裁剪所有内窥镜高斯 | `gs/helpers.py` L8 | 改为 `near` 平面（0.01m） |
| float64/double CUDA 类型错误 | `gs.py` L97 | 渲染前强制 `.to(torch.float32)` |
| camera_id 硬编码为 1 | `eval.py` L324 | `cfg.train.get('camera_id', 1)` |
| EMD 度量 O(n²) 过慢 | `metric_eval.py` | 移除 EMD |
| GS 动态渲染粒子跟踪算法 | `gs.py` L141-167 | 见 2.5 节 |

### 2.5 GS 动态渲染算法重构 ⭐

**问题发现过程：**
1. 原始 per-step 增量形变：37 步后 GS 粒子收缩 68-82%
2. 尝试 cumulative 形变：GS 粒子膨胀 20 倍
3. 诊断测试（4 种方案）：证明问题是**粒子动力学模型质量**而非插值算法

**最终方案（commit `b07f594`）：**
- 移除 SVD 骨骼蒙皮 + 四元数混合（`interpolate_motions`）
- 改为直接 KNN 加权平均：每个 GS primitive 位置 = 其邻近粒子位置的加权平均
- 效果：与原始算法数学等价，但无 SVD 数值不稳定性（rank-1 F、Bad R、F det<0）

```python
# 新方案（gs.py rollout_and_render）
weights = self.knn_weights(pts_initial, xyz_0)  # 一次性计算
for i in range(1, len(pts_list)):
    xyz = weights @ pts_list[i]  # 加权平均追踪粒子运动
```

### 2.6 mkdir overwrite Bug 修复

`render()` 每个 episode 被调用一次，`mkdir(image_root, overwrite=True)` 删除所有已渲染的 episode 子目录。只有最后一个 episode 的 GS 输出存活。

**修复：** 父目录改用 `overwrite=False, resume=True`，仅 episode 子目录保留 overwrite 行为。

---

## 三、可视化产出

### 3.1 标准 GS 渲染 — Episode 1

GS 粒子动态重建结果，三种背景模式对比。

<video controls width="720" poster="experiments/output/crcd/report_figures/pv_gs_episode_0001.png">
  <source src="experiments/log/crcd_mini/train/eval/dataset/001000/pv_gs/episode_0001.mp4" type="video/mp4">
</video>

**GS + 黑背景** — 纯粒子几何，不掺杂场景信息。
<video controls width="720" poster="experiments/output/crcd/report_figures/pv_gs_gt_episode_0001.png">
  <source src="experiments/log/crcd_mini/train/eval/dataset/001000/pv_gs_gt/episode_0001.mp4" type="video/mp4">
</video>

**GS + 真实 RGB 叠加** — 验证粒子是否覆盖正确的手术组织区域。
<video controls width="720" poster="experiments/output/crcd/report_figures/pv_gs_bg_episode_0001.png">
  <source src="experiments/log/crcd_mini/train/eval/dataset/001000/pv_gs_bg/episode_0001.mp4" type="video/mp4">
</video>

**GS + 桌面/夹具背景** — 展示粒子在 PGND 模拟空间中的位置。

### 3.2 高亮 GS 粒子可视化 — Episode 2（调试用）

将 GS 粒子统一染成鲜艳绿色，直观判断粒子覆盖范围和空洞。

<video controls width="720" poster="experiments/output/crcd/report_figures/highlight_green_episode_0002.png">
  <source src="experiments/output/crcd/highlight_green/episode_0002.mp4" type="video/mp4">
</video>

**纯绿色高亮 GS** — 一眼看出哪些像素是 GS 贡献的，哪些是空洞。
<video controls width="720" poster="experiments/output/crcd/report_figures/highlight_green_overlay_episode_0002.png">
  <source src="experiments/output/crcd/highlight_green_overlay/episode_0002.mp4" type="video/mp4">
</video>

**绿色 GS + 真实手术图像** — 判断粒子跟踪的是器械还是组织。

### 3.3 绿色 GS + 真实背景叠加 — Mini 数据全量

<video controls width="720" poster="experiments/output/crcd/report_figures/mini_overlay.png">
  <source src="experiments/output/crcd/mini_overlay.mp4" type="video/mp4">
</video>

---

## 四、当前限制与已知问题

### 4.1 模型质量问题
- mini 数据集（300 帧，2 集训练，200 iter）上模型动力学不稳定
- 粒子在 5-30 步后漂移到模拟边界崩塌
- 全量 A_1 数据集训练尚未运行

### 4.2 机器人数据
- 当前为 PSM 关节空间（measured_js），postprocess `load_robot()` 期望笛卡尔位姿
- 需要正运动学转换或下游适配

### 4.3 GroundingDINO
- "surgical instrument." 提示词对手术器械检测效果待验证

### 4.4 数据范围
- 仅 A_1 完成端到端测试，B/C 组未处理

### 4.5 PGND 粒子与组织对应关系
- GS 粒子无法准确反映手术组织结构的形变与运动
- 粒子跟踪到的运动特征与实际组织解剖结构变化之间存在明显差距
- 可能原因：粒子初始化依赖深度图质量（SGBM 立体匹配噪声较大），且 mask 区域覆盖不够精确

### 4.6 A_1 全量训练速度
- 全量 A_1（~10000 帧，134 sub_episodes）训练速度远低于预期
- 初步判断瓶颈在于大量 Python 循环反复执行，中间存在大量等待/空闲时间
- 需要进一步 profiling 确认具体热点

---

## 五、Git 提交记录

```
34d5a79 fix: prevent render() from overwriting parent GS output directories
b07f594 fix: replace interpolate_motions with weighted-average GS tracking
5b7766f fix: cumulative motion interpolation in GS rendering
9247a87 fix: GS rendering for CRCD — static splat, float32, z_threshold, EMD removal
8ad3c85 fix: CRCD rendering pipeline — path bugs, depth double-division, camera_id, z_threshold
09e07ea fix: postprocess PCD threshold + training optimization
b206263 add Claude Code dev environment: tmux startup script + CLAUDE.md
04ccba6 update dev log: 2026-05-18 progress (depth format fix, mini dataset, postprocess verification)
a6f116f scheme A pipeline: CRCD single-view RGBD adaptation with postprocess integration
```

---

## 六、下一步计划

1. **运行全量 A_1 训练** — 使用修复后的 pipeline 对完整 A_1 数据训练 PGND 模型
2. **B/C 组数据处理** — 扩展至其余 CRCD 子组
3. **机器人数据适配** — 关节空间 → 笛卡尔空间转换
4. **GroundingDINO 优化** — 针对手术器械调整 prompt 或微调

---

## 附录：关键文件索引

| 用途 | 路径 |
|------|------|
| 开发日志 | `CRCD_ADAPTATION_LOG.md` |
| 管线入口 | `pipeline/run_pipeline.py` |
| 后处理入口 | `experiments/real_world/run_crcd_postprocess.py` |
| GS 渲染核心 | `experiments/train/gs.py` |
| 评估入口 | `experiments/train/eval.py` |
| Mini 训练配置 | `experiments/log/crcd_mini/train/hydra.yaml` |
| 可视化输出 | `experiments/log/crcd_mini/train/eval/dataset/001000/pv_gs*/` |
| 高亮 GS 输出 | `experiments/output/highlight_*/` |
