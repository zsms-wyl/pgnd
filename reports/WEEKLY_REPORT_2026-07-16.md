# 周报 (2026-07-10 ~ 2026-07-16)

## 一、深度质量验证与 EH-SurGS 深度约束评估

### 1.1 SuPer 官方 RAFT-Stereo 深度

Python-SuPer 仓库提供了专门微调的 RAFT-Stereo 预训练权重。使用该权重重新生成了 Super 数据集的深度图，替代了之前 Middlebury 通用权重版本。

<video src="experiments/log/tracking_viz/super/0_gt.mp4" controls width="100%"></video>

↑ GT 原始视频（30 帧）

**深度质量对比：**

| 深度来源 | 值域 | 唯一值数 | std |
|---------|------|--------|-----|
| 旧 RAFT-Stereo (Middlebury) | 56-94mm | 35-38 | 5.0 |
| 新 SuPer RAFT-Stereo | 65-117mm | 43-53 | 6.0 |

![深度对比：左RGB | 中旧深度(几乎纯色) | 右新深度(可见组织起伏)](experiments/log/data/Super_processed/depth_compare_frame0.png)

↑ 深度可视化对比：旧版 RAFT-Stereo 深度几乎平坦（中），新版 SuPer 官方权重深度有明显组织起伏（右），与 RGB 图像结构一致。

### 1.2 EH-SurGS 深度约束效果

将逆深度 L1 loss 整合到 GS 训练管线中，在 Grasp1 和 Super 数据集上测试：

<video src="experiments/log/tracking_viz/grasp1/10_grasp1_gs_sgbm_only.mp4" controls width="100%"></video>

↑ EH-SurGS 深度约束在 Grasp1 上的渲染结果：第一帧后崩坏

| 方法 | 深度中位误差 | RGB PSNR | 结论 |
|------|-----------|----------|------|
| 静态 GS (无深度) | 1 mm | 16.41 dB | 基线 |
| 静态 GS + 逆深度 L1 | 1 mm | 16.34 dB | 无用 |
| 双视图 GS (左+右目, 5mm基线) | 14 mm | 16.21 dB | 更差 |

**结论：深度约束在单视图 GS 上完全无效。** 初始 PCD 已经提供了 1mm 精度的深度，任何额外的深度 loss 都无法进一步改善。渲染崩坏来自 PGND 形变管线的坐标系不匹配（已在上周修复），不是深度问题。

## 二、Endo-4DGS 实现与评估

### 2.1 方法原理

Endo-4DGS (MICCAI 2024) 专为**单目内窥镜**场景设计：
- Depth-Anything → 相对深度 → 反投影 → 相机坐标系 3D 点云 → 高斯初始化
- HexPlane 时空编码 + 多解码头形变场 → 多帧联合训练

关键设计：深度做**初始化**而非监督信号，解决单视图 GS 的几何初始化问题。

### 2.2 实现

- Depth-Anything V2 (ViT-Small) 集成，生成 Super 数据相对深度
- SuPer metric 深度替代伪深度，直接反投影到相机坐标系
- 形变场实现：MLP (pos+time → displacement) + ranking loss + 边缘感知平滑
- 形变场退化后改为直接位移表 (per-gaussian per-frame)

### 2.3 实验结果

**静态重建质量：**

| 初始化方式 | 深度中位误差 | PSNR |
|----------|-----------|------|
| Depth-Anything 伪深度 | 19 mm | 14.42 dB |
| SuPer metric 深度 | 1 mm | 15.36 dB |
| PCD 原始点云 | 1 mm | 16.34 dB |

**形变场渲染效果：**

<video src="experiments/log/tracking_viz/super/4_4dgs_10frames.mp4" controls width="100%"></video>

↑ Endo-4DGS 直接位移表方案 (10 帧, 帧间距 15)：帧间插值存在不收敛

| 方案 | 帧数 | 位移标准差 | 现象 |
|------|------|---------|------|
| MLP 形变场 | 5 | 0.3 mm | 所有高斯点均匀移动，无空间差异 |
| MLP + 零初始化 | 5 | 0.3 mm | 同上，零初始化无效 |
| 直接位移表 | 5 | 4.2 mm | 空间差异出现，但插值崩溃 |
| 直接位移表 | 10 | 4.8 mm | 空间差异保留，仍不收敛 |

### 2.4 形变场退化分析

MLP 形变场 (pos+time → displacement) 收敛到近乎常数输出：
- 所有 5w 高斯点位移均值 17mm，标准差仅 0.3mm
- 时变幅度 0.8mm（几乎不随时间变化）
- 原因：RGB loss 能在不需要空间变化位移的情况下拟合各帧

直接位移表虽然实现了差异化运动，但训练帧之间纯线性插值在组织非刚性形变下无法保持一致性。

## 三、PGND 训练配置修复

之前 PGND 训练存在配置问题：`gripper_forcing`、`uniform` 训练/eval 不一致，`loss_factor_v=0` 未开启速度监督。修复后粒子位移从 5mm 恢复至 13cm。

## 四、后续：逐层排查计划

用官方的 EH-SurGS/Endo-4DGS 代码在官方数据上跑通，然后逐层迁移到我们的数据：

```
官方数据能否成功？
├─ 不能 → 环境、依赖、代码或配置问题
└─ 能
   ↓
你的数据单帧能否正确反投影？
├─ 不能 → 深度、内参、尺度、坐标系问题
└─ 能
   ↓
单帧静态 Gaussian 能否重建？
├─ 不能 → Gaussian 初始化或渲染参数问题
└─ 能
   ↓
多帧关闭形变能否运行？
├─ 不能 → mask、帧间数据或训练采样问题
└─ 能
   ↓
打开普通形变场能否运行？
├─ 不能 → deformation 训练不稳定
└─ 能
   ↓
打开生命周期和运动层级
├─ 失败 → EH-SurGS 特有模块问题
└─ 成功 → 才接 PGND
```

当前我们在"单帧能否正确反投影"和"单帧静态重建"之间卡住了——反投影可行（深度内参正确），但单帧重建质量不足以支撑后续形变。
