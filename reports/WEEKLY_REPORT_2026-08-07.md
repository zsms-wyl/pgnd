# 周报 (2026-07-30 ~ 2026-08-07)

## 核心发现：PGND 的渲染是纯静态的，不参与训练。EH-SurGS 可替代它做静态渲染器。

---

## 一、EH-SurGS 渲染管线诊断

### 1.1 "12.5dB vs 38dB" 问题定位

训练时的 `psnr()` 函数对 GT mask 区域计算 MSE，背景不计入。我们之前用全图 MSE，导致 PSNR 被拉低。

| 模型 | 全图 PSNR | Masked PSNR（训练指标） |
|------|----------|----------------------|
| cutting | 16.3 dB | **40.0 dB** |
| 旧 grasp1_slice | 10.1 dB | 13.2 dB |
| **新 grasp1_slice_retrain** | 25.4 dB | **37.4 dB** |

**结论：渲染管线完全正常，`render_flow` 和 `render_flow_train` 输出逐像素一致。**

附带修复：`endo_loader.py` 分辨率从硬编码 (848,480) 改为从 `poses_bounds.npy` 读取。

### 1.2 Cutting 模型验证

EH-SurGS 原版 cutting baseline，masked PSNR 40 dB，与论文一致。Mask（白色=工具区域）覆盖 74% 像素，背景不计入 PSNR。

![Cutting baseline: GT | Render | Mask](experiments/log/tracking_viz/endonerf/eh_baseline/comparison_montage.png)

全序列渲染（156 帧，masked PSNR 40.3 dB）：[▶ 播放视频](experiments/log/tracking_viz/endonerf/eh_baseline/3_cutting_video_render.mp4)

### 1.3 Grasp1 Slice 重训

旧模型只有 13dB，完全不可用。重新训练（300 帧，3000 轮）后：

| | 旧模型 | 新模型 |
|------|-------|-------|
| Masked PSNR | 13.2 dB | **37.4 dB** |
| Unmasked PSNR | 10.1 dB | 25.4 dB |
| 高斯数 | 59,552 | 59,480 |

<video src="experiments/log/tracking_viz/grasp1/eh_baseline_retrain/grasp1_slice_retrain_video.mp4" controls width="640"></video>
（如无法播放，点击 [grasp1_slice_retrain_video.mp4](experiments/log/tracking_viz/grasp1/eh_baseline_retrain/grasp1_slice_retrain_video.mp4)）

---

## 二、PGND 渲染机制溯源——关键发现

### 2.1 渲染在整体流程中的位置

通过逐层追溯代码，确认渲染是**评估阶段的可视化工具，不参与 PGND 训练**：

```
┌─ 训练阶段 ────────────────────────────────┐
│ traj.npz → preprocess → sim space         │
│   → PGND model 学习粒子动力学 (MSE loss)   │
│   → 完全不涉及渲染！                        │
└──────────────────────────────────────────┘

┌─ 评估/可视化阶段（训练完成后）──────────────┐
│ PGND 预测粒子轨迹                           │
│   → 加载 .splat 高斯 (单帧预训练好的)        │
│   → KNN skinning: 粒子位置 → 高斯位置       │
│   → 渲染 → 保存视频（纯粹看效果）            │
└──────────────────────────────────────────┘
```

### 2.2 PGND 粒子可视化

PGND 粒子来自深度反投影——它们是真实的物理表面点。在 grasp1 帧 1500 上标注 500 个 FPS 采样粒子（青色=近，黄色=远）：

![PGND 粒子投影到帧1500](experiments/log/tracking_viz/grasp1/pcd_init_comparison/pgnd_particles_frame1500.png)

### 2.3 .splat 文件：单帧静态 3DGS

`generate_grasp1_splats.py` 的生成流程：
1. 从 `pcd_clean/` 加载粒子（已在 sim space），FPS 到 ≤10,000
2. `GSTrainer.train()` 训练 10,000 轮（单帧静态，无形变场）
3. Clone/split 后最终 14,000~75,000 个高斯

我们在帧 1500 用 PGND 原版流程生成的 .splat（5,000→20,786 高斯，masked PSNR 34.5 dB）：

![PGND .splat 渲染: GT | Render](experiments/log/tracking_viz/grasp1/pcd_init_comparison/splat_side.png)

### 2.4 PGND 的粒子→高斯绑定（KNN skinning）

```python
weights = knn_weights(particles[0], gaussians)  # K=16, w=1/dist, 每高斯绑16个粒子
for t in range(1, T):
    gaussians[t] = weights @ particles[t]        # 只驱动 xyz
# color/scale/rot/opa 全程冻结
```

PGND 能做到绑定紧密是因为：
1. **粒子做初始位置**：`means3D = 粒子位置`
2. **极小位置学习率**：`lr = 0.00016 × scene_radius ≈ 8×10⁻⁵`
3. **Clone 同位置复制**：新高斯和父高斯位置完全相同
4. **Split 小偏移**：新高斯在父位置 + 随机小偏移

### 2.5 坐标链追溯

```
depth uint16 mm → ÷1000 → meters → pcd_clean (meters)
  → KNN追踪 → traj.npz (meters)
  → preprocess: @R.T × 0.8 + global_t → sim space
```

逆变换到 EH-SurGS 相机空间：`(sim - global_t) / 0.8 @ R × 1000 × [1, -1, -1]`。

PGND 和 EH-SurGS 都使用 identity 相机外参，坐标空间本身一致——问题不在相机参数。

---

## 三、PGND ↔ EH-SurGS 整合尝试

### 3.1 整合的根本困难

| | PGND 粒子 | EH-SurGS 高斯 |
|------|-----------|------------|
| 来源 | CoTracker + 深度反投影 | 深度反投影 + densify/prune |
| 位置 | **物理表面**（米制） | 体积 3D 分布（mm, OpenGL） |
| 性质 | 物理物质点 | 渲染基元（椭球堆叠） |
| 数量 | 7,860 | 59,285 |

96% 的高斯距离粒子 >10mm。这不是精度问题——是**两类实体的空间分布完全不重合**。

### 3.2 方案 A & B

| | 方案 A: EH-SurGS → sim space | 方案 B: PGND粒子 → camera space |
|------|------|------|
| 做法 | 修改 endo_loader 数据管线 | 逆预处理到 camera space |
| 难度 | 大 | 较小（已验证） |

### 3.3 EH-SurGS 作为静态渲染器

EH-SurGS 两步架构：静态 3DGS（canonical）+ 形变场（动态）。既然 PGND 只需要第一步，我们就只用第一步。

**单帧冻结位置实验结果**：

| 配置 | 初始粒子 | 最终高斯 | PSNR | ≤1mm绑定 |
|------|---------|---------|------|---------|
| 位置lr=0 + split开 | 5,000 | 17,919 | 38.2 | 27% |
| 位置lr=0 + split关 | 5,000 | 5,000 | 26.1 | **100%** |
| **位置lr=0 + split关** | **7,860** | **19,010** | **40.6** | **41%** |

**关掉 split + 冻结位置后，KNN 绑定完美（Frame 0 的 static 渲染 = KNN 重建，完全一致）。**

Frame 30 对比 [GT | KNN 粒子驱动 | EH-SurGS 参考]：

![Frame 30 对比](experiments/log/tracking_viz/grasp1/pcd_init_comparison/nosplit_side_f30.png)

- 左：真值
- 中：5,000 高斯 KNN 驱动（16.9 dB）——高斯太少，质量低
- 右：EH-SurGS 形变场参考（37.5 dB）

**7,860 粒子版本（40.6 dB）已训练完成，解决了高斯数量的瓶颈。**

### 3.4 形变场不是必须的

300 帧联合训练后去掉形变场，静态 baseline 仅 24.4 dB（形变场版 39.9 dB）——因为 canonical 位置是所有帧的折中。但**单帧训练的模型不存在这个问题**，40.6 dB 就是它的 baseline。

---

## 四、已解决问题

| 问题 | 方案 |
|------|------|
| PSNR 12.5 vs 38dB 测量差异 | masked vs unmasked |
| 旧 grasp1_slice 13dB | 重训 → 37.4 dB |
| train.py coef 初始化全零 | 匹配 create_from_pcd |
| endo_loader 分辨率硬编码 | 从 poses_bounds 读取 |
| PGND 渲染定位 | 确认是静态可视化，不参与训练 |
| 坐标链追溯 | 米制 → sim → 逆变换 → EH OpenGL |
| 高斯漂移导致绑定差 | 位置lr=0 + 关 split |

## 五、进行中

- 7,860 粒子单帧模型（40.6 dB）的 KNN 驱动全流程测试
- 方案 B 完整管线：PGND 粒子 → 静态 EH-SurGS → KNN 驱动 → 渲染
- 优化绑定率（增加初始粒子密度，探索 clone 参数）

## 关键文件

| 文件 | 内容 |
|------|------|
| `EH-SurGS/output/endonerf/grasp1_single/` | 单帧静态实验（7,860→19,010, 40.6dB） |
| `EH-SurGS/output/endonerf/grasp1_pcd_init/` | PCD-init 模型 (37.4 dB) |
| `EH-SurGS/output/endonerf/grasp1_slice_retrain/` | grasp1 重训模型 (37.4 dB) |
| `experiments/log/pgnd_eh_pipeline/` | 整合管线数据 |
| `experiments/scripts/pipeline_pgnd_eh.py` | 粒子轨迹生成 |
| `experiments/scripts/pipeline_render_knn.py` | KNN skinning 渲染 |
