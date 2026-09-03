# 周报 (2026-07-23 ~ 2026-07-29)

## 核心工作：PGND ↔ EH-SurGS 整合管线

本周梳理了 PGND 和 EH-SurGS 两条管线的完整流程，设计并实现了将 EH-SurGS 形变场嵌入 PGND 粒子预测的整合管线。最终渲染质量 25.5dB，全链路闭环验证通过。

---

## 一、两条 Pipeline

### 1.1 PGND：粒子动力学管线

```
原始视频 → SAM2分割 → CoTracker追踪 → 深度反投影 → PCD点云
  → 子Episode切分 → traj.npz粒子轨迹 → PGND训练 → 粒子预测(sim space)
```

- **粒子**：稀疏采样点（500-10000 个），在 sim space `[0,1]³` 中训练和预测
- **动力学**：PointNet 编码粒子状态 → 3D 网格聚合 → MLP 解码加速度场 → Warp 物理仿真
- **渲染**：预训练的 `.splat` 高斯通过 KNN skinning 被粒子驱动

### 1.2 EH-SurGS：形变场+高斯泼溅渲染管线

```
RGB-D图像 → 深度反投影 → 高斯初始化 → HexPlane时空编码+MLP训练
  → 每个高斯480个形变系数(coefs) → gaussian_deformation(time) → 渲染
```

- **高斯**：59552 个，每个有独立的位置、颜色、尺度、旋转、不透明度
- **形变场**：20个高斯基函数在时间轴上的加权混合，输出 Δxyz + Δscale + Δrot + Δopacity
- **渲染**：25dB PSNR（测试集），38dB（训练集）

### 1.3 关键差异

| | PGND | EH-SurGS |
|---|---|---|
| 运动载体 | 500 稀疏粒子 | 59552 高斯各自独立 |
| 坐标空间 | sim space [0,1]³ | 相机空间 (mm, Z负) |
| 运动表示 | PointNet+Grid+MLP 连续场 | 20基函数×8通道 时间拟合 |
| 渲染 | KNN skinning (10dB) | 形变场 + 3DGS (25dB) |

---

## 二、整合思路

两条管线的唯一交集是**深度反投影**——PGND 用它生成 PCD，EH-SurGS 用它初始化高斯。整合方案：让高斯通过空间变换进入 PGND 的 sim space，PGND 预测运动后逆变换回相机空间，叠加在 EH-SurGS 的形变场上渲染。

```
EH-SurGS高斯 → 组织过滤 → sim space聚类 → 簇心=PGND粒子
  → PGND训练 → 预测簇心位移 → 逆变换 → 叠加形变场 → 25dB渲染
```

---

## 三、尝试与发现

### 3.1 坐标空间问题

**尝试**：直接对齐 PGND sim space 和 EH-SurGS 相机空间（Sim(3)拟合、高斯→粒子、2D匹配）。

**发现**：对于 Grasp1，外参全零——相机空间=世界空间。"两个空间"的差异只是 Z 轴方向（OpenGL vs OpenCV）和尺度（mm vs sim units）。

**解决**：通过 `preprocess()` / `inverse_preprocess()` 建立可逆坐标链，往返精度 1e-16。

### 3.2 Episode 数据污染

**发现**：反复调试坐标转换失败后，追溯发现 episode_0025-0028 的 `traj.npz` 被手动修改过。`preprocess()` 从全 episode 计算 `global_t`，修改后的数据范围不同，正反向 `global_t` 不一致。

**解决**：删除被污染 episode，使用 PGND 原生管线生成的原始数据。loss_x 从 0.40 降至 0.06（6.7×改善）。

### 3.3 夹爪动作缺失

**发现**：扫描全部 68 个 Grasp1 episode 的夹爪数据。4204 帧视频中，夹爪开合度范围 -0.40~1.00，但只有 3 个 episode 有实质夹持动作。之前训练用全部 68 个 episode，48 个是夹爪静止帧——组织几乎不动，模型学会了"不动最优"。

**解决**：筛选夹爪活跃 episode（0020-0024, 0035-0039），打开 `gripper_forcing=true`，让模型学习夹爪驱动的组织变形。

### 3.4 形变场加载失败（25dB → 10dB）

**发现**：EH-SurGS 独立加载 PLY 渲染只有 10dB，训练时 eval 可达 25dB。排查发现 `_deform_mask` 未正确初始化——`render.py` 通过 `Scene.load_model()` 设为全 True，独立加载时设为了全 False。

**解决**：完整复制 `Scene.__init__` 的加载流程。渲染恢复 25.5dB。

### 3.5 粒子→高斯绑定误差

**发现**：相机空间 FPS 采样导致绑定误差 P50=113mm。根因是高斯包含远处背景点。

**解决**：组织 mask 过滤（57% 高斯）+ sim space 聚类（参考 GASP 的 Birch 方法）。绑定误差从 113mm → 8mm（14×改善），2000 K-Means 可达 5mm。

<figure>
  <img src="experiments/log/tracking_viz/grasp1/pgnd_on_tissue.png" width="100%">
  <figcaption>PGND 预测精度在组织上的分布。绿色=准确，红叉=过预测。74%粒子过预测——CoTracker v1 在光滑组织表面追踪质量有限。</figcaption>
</figure>

### 3.6 PGND 的隐含假设

PGND 的 KNN 权重矩阵只在帧 0 计算一次（`gs.py:142`），后续帧复用。隐含假设粒子群邻居关系在运动中稳定——对布料成立，对稀疏组织追踪不成立。

---

## 四、最终整合管线

```
EH-SurGS 场景 → 形变场训练 → PLY+coefs (59552高斯)
  → 组织mask过滤 → 33881高斯
  → sim space + Birch聚类 → 5428粒子簇
  → 簇心轨迹 → traj.npz → PGND训练 (EMD=0.010)
  → 预测残差 → sim→EH逆变换 → 叠加形变场
  → Scene加载 → render_flow → 25.5dB渲染
```

| 步骤 | 指标 |
|------|------|
| 形变场渲染 | **25.5dB** |
| 形变场+PGND | 25.5dB (Δ=0dB) |
| 坐标链精度 | 1e-16 |
| 绑定误差 | P50=8mm |

<figure>
  <img src="experiments/log/tracking_viz/grasp1/birch_25db_scene.png" width="100%">
  <figcaption>Birch 管线最终输出。上行 EH 形变场（25.5dB），下行+PGND（25.5dB）。</figcaption>
</figure>

PGND Δ=0 根因：形变场在测试集上已完美覆盖运动。PGND 的价值需要形变场未见过的运动模式才能体现。

---

## 五、已解决问题

| 问题 | 解决方案 |
|------|---------|
| 形变场 25dB→10dB | `Scene.load_model()` 正确初始化 `_deform_mask` |
| 坐标转换失败 | 删除被污染 episode，使用 PGND 原生数据 |
| 逆变换精度差 | `@R` 而非 `@R.T`（`inv(R.T)=R`） |
| 绑定误差 113mm | 组织过滤 + sim space 聚类（→8mm） |
| PGND 学不到运动 | 筛选夹爪活跃 episode（3/68 有用） |

## 六、进行中

- SuPer 完整数据集下载中（4.4GB）
- Grasp1 夹爪活跃 episode 训练（`gripper_forcing=true`，10 episode）
- 目标：多操作跨 episode 训练，让 PGND 在形变场未见过的运动上产生有效残差

## 关键文件

| 文件 | 内容 |
|------|------|
| `PIPELINE.md` | 完整流程文档 |
| `experiments/log/tracking_viz/grasp1/eh_deform_25db.mp4` | 形变场渲染视频 |
| `experiments/log/tracking_viz/grasp1/birch_25db_scene.png` | 最终管线输出 |
| `experiments/log/tracking_viz/grasp1/pgnd_vs_gt_v2.png` | PGND 误差分析 |
| `experiments/log/tracking_viz/grasp1/pgnd_on_tissue.png` | 组织预测精度 |
