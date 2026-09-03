# PGND 周报 (2026-06-04)

本周在 SuPer 和 Grasp1 两个手术数据集上验证了 PGND 管线的端到端可行性。SuPer 上重点对比了旧版（通用 mask + 旧 EEF）与新版（tissue mask + SAM2 器械尖端追踪）的渲染效果。

---

## 数据集概况

| | SuPer | Grasp1 |
|---|---|---|
| 来源 | UCSD ARCLAB 公开数据集 | 自行采集（70GB rosbag） |
| 手术机器人 | da Vinci | da Vinci（单个 PSM） |
| 组织类型 | 鸡/牛肉 | — |
| 图像 | 立体内窥镜，640×480 | 立体内窥镜 |
| 深度 | 预计算（Monodepth2） | 无 |
| 语义分割 | 预标注（DeepLabV3+，4类） | 无 |
| 标定 | 提供 da Vinci 内参 | 无（自行立体自标定） |
| 机器人数据 | 无（哑元填充） | PSM 关节角 |

---

## 一、SuPer 数据集

### A. 旧版：通用 mask + 旧 EEF 轨迹

#### 原始组织（mask 抠图）
<video src="experiments/log/tracking_viz/super/1_真值-原始组织照片(mask抠图).mp4" controls width="640"></video>

#### GT 完美追踪 3DGS 渲染（参考上限）
<video src="experiments/log/tracking_viz/super/5_真值-GS渲染(完美追踪).mp4" controls width="640"></video>

#### PGND vs GT 对比
<video src="experiments/log/tracking_viz/super/5_pgnd_vs_gt.mp4" controls width="960"></video>

#### 2D 误差热力图
<video src="experiments/log/tracking_viz/super/5_pgnd_error_2d.mp4" controls width="640"></video>

#### PGND 预测 3DGS 渲染
<video src="experiments/log/tracking_viz/super/3_PGND预测-GS渲染.mp4" controls width="640"></video>

#### PGND 预测 3DGS 渲染（带背景）
<video src="experiments/log/tracking_viz/super/4_PGND预测-GS带背景.mp4" controls width="640"></video>

---

### B. 新版：tissue mask + SAM2 器械尖端追踪（ckpt 002000，3D MDE 0.0068, CD 0.0066）

改进点：mask 改用 "surgical tissue." 更精准覆盖组织区域；EEF 轨迹从 SAM2 追踪的器械尖端获取，替换原来的固定深度。

#### GT 完美追踪 3DGS 渲染（参考上限）
<video src="experiments/log/tracking_viz/super/5_真值-GS渲染(完美追踪).mp4" controls width="640"></video>

#### PGND vs GT 对比
<table>
<tr>

<td><video src="experiments/log/super/train/eval/dataset/002000/pv/episode_0000.mp4" controls width="470"></video><br>Pred</td>
<td><video src="experiments/log/super/train/eval/dataset/002000/pv/episode_0000_gt.mp4" controls width="470"></video><br>GT</td>
</tr>
</table>

#### PGND 预测 3DGS 渲染
<video src="experiments/log/super/train/eval/dataset/002000/pv_gs/episode_0000.mp4" controls width="640"></video>

#### PGND 预测 3DGS（带背景）
<video src="experiments/log/super/train/eval/dataset/002000/pv_gs_bg/episode_0000.mp4" controls width="640"></video>

#### SAM2 器械尖端追踪（2D）
<video src="experiments/log/tracking_viz/super/4_sam2_skeleton_tip.mp4" controls width="640"></video>

#### 工具接触点检测（新旧方法对比）
<video src="experiments/log/tracking_viz/super/contact_old_vs_new.mp4" controls width="640"></video>

---

## 二、Grasp1 数据集

从 70GB rosbag 提取 4205 帧立体图像对，自行标定 + FK 生成 PGND 格式。55 episodes 训练 25000 iterations。SGBM 深度覆盖率仅 21.7%，3D 追踪误差 ~88mm。

### 原始手术视频
<video src="experiments/log/tracking_viz/grasp1/grasp1_raw.mp4" controls width="640"></video>

### SAM2 组织分割
<video src="experiments/log/tracking_viz/grasp1/7_grasp1_seg_overlay.mp4" controls width="640"></video>

### CoTracker 追踪（SGBM 深度）
<video src="experiments/log/tracking_viz/grasp1/6_grasp1_slice_tracking.mp4" controls width="640"></video>

### PGND vs GT（SGBM 深度）
<video src="experiments/log/tracking_viz/grasp1/8_grasp1_pgnd_vs_gt.mp4" controls width="960"></video>

### PGND vs GT（均匀采样）
<video src="experiments/log/tracking_viz/grasp1/9_grasp1_uniform_pgnd_vs_gt.mp4" controls width="960"></video>

### Eval 点云渲染（ep 18-22, ckpt 25000）
<table>
<tr><td><video src="experiments/log/grasp1/train/eval/dataset/025000/pv/episode_0018.mp4" controls width="300"></video></td>
<td><video src="experiments/log/grasp1/train/eval/dataset/025000/pv/episode_0018_gt.mp4" controls width="300"></video></td></tr>
<tr><td><video src="experiments/log/grasp1/train/eval/dataset/025000/pv/episode_0019.mp4" controls width="300"></video></td>
<td><video src="experiments/log/grasp1/train/eval/dataset/025000/pv/episode_0019_gt.mp4" controls width="300"></video></td></tr>
<tr><td><video src="experiments/log/grasp1/train/eval/dataset/025000/pv/episode_0022.mp4" controls width="300"></video></td>
<td><video src="experiments/log/grasp1/train/eval/dataset/025000/pv/episode_0022_gt.mp4" controls width="300"></video></td></tr>
</table>

---

## 三、立体深度改进：SGBM → RAFT-Stereo

SGBM 在手术纱布重复纹理上严重失效，替换为 RAFT-Stereo：

| 指标 | SGBM | RAFT-Stereo |
|------|------|-------------|
| 有效深度覆盖率（整图） | 21.7% | **99.2%** |
| 组织区域覆盖 | 21.7% | **79.0%** |
| 每帧耗时 | <0.01s | 0.1s |

RAFT-Stereo 深度已对 1500-1800 帧重新生成，sub_episodes 25-28 及预处理完成。Warp 已升级到 1.14.0（支持 Blackwell sm_120），训练启动中。

---

## 四、主要困难与解决

| 困难 | 解决方案 |
|------|----------|
| Grasp1 无标定 | 自行立体自标定（ORB + 本质矩阵分解） |
| PSM 输出关节角 | 实现 da Vinci PSM 正向运动学 |
| 立体深度在纱布上失效 | SGBM → RAFT-Stereo，覆盖率提升 4.5x |
| Warp Blackwell 不兼容 | 1.1.0 → 1.14.0，API 适配（DeviceLike, matrix_from_rows） |
| 深度范围过大丢粒子 | 限制 [200,1200]mm 匹配 clip_bound |
| 器械交互无法准确追踪 | SAM2 追踪器械尖端 → 替换 EEF 轨迹 |

---

## 五、下周计划

1. 完成 Grasp1 RAFT-Stereo 深度训练与评估
2. 量化 RAFT-Stereo vs SGBM 的 3D 误差改善
3. 若效果显著，把所有帧深度用 RAFT-Stereo 重建并完整训练
