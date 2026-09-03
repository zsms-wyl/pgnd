# 静态组织 3D 提取方法体系（grasp5 验证版）

> 目标：从内窥镜双目视频单帧中，重建"台面上组织"的精确 3D 结构，作为 PGND 物理预测的粒子输入。
> 本文档是**静态基线**（单帧/静止段），动态追踪将在此体系上扩展。
> 数据：grasp5（SuPer ECM 同源设备，1920×1080 双目，5.3mm 基线）。

---

## 〇、体系总览

```
[1 数据准备] bag → 左右目帧对（时间戳配对）
      ↓
[2 几何标定] 官方 Camera Matrices → stereoRectify 度量校正
      ↓
[3 深度重建] iRAFT-Stereo（校正对）→ fxB/disp
      ↓
[4 语义分割] GroundingDINO 检测框 → SAM2 分割 → 用户标注校准
      ↓
[5 台面识别] 主导平面 IRLS + 几何平坦度类 → 台面平面/台面 mask
      ↓
[6 组织体构建] 同学管线（反投影→平面→高度场→分层粒子）
      ↓
[7 验证] 同视角叠加 / 底面网格透视 / 3D 预览
      ↓
[8 交付] 粒子 npz（xyz + 台面平面）+ PLY / 网格
```

每个模块的输入输出、关键参数、验证方法、已知坑如下。

---

## 1. 数据准备

**输入**：grasp5.bag（ROS bag，1644 帧）
**输出**：`grasp5_processed/episode_0000/camera_{0,1}/rgb/000000.jpg` + timestamps.txt + robot/joint_states.npz

| 步骤 | 方法 |
|---|---|
| 帧配对 | 右图按左图时间戳最近邻（50ms 容差），无丢帧 |
| 图像解析 | ROS Image 消息 struct 手工解析 → BGR |
| 关节状态 | JointState 消息规范解析（header→name[]→position[]，7 关节） |

**已知坑**：bag 无 camera_info、无深度话题（深度全靠重建）；viewer 流与 slave 流内容不同。

---

## 2. 几何标定（度量校正）

**关键原则：一切 3D 的前提是真实度量校正。** 曾用错三种标定，全部导致几何错误。

| 错误方案 | 后果 |
|---|---|
| Hartley 无标定校正（F 矩阵） | 仅投影意义，平面弯曲，度量不可用 |
| SuPer ECM 标定 ×2 近似 | y 差碰巧 0.25px，但 fx=1958 与官方 1743 差 19% → 尺度错 5 倍（0.5m vs 真实 0.1m） |
| remap 后按映射表尺寸定 fxB | fxB 错放 2 倍 |

**正确方法**（grasp5 官方 Camera Matrices）：
```python
K1, D1, K2, D2, R, T  # 官方 YAML
R1, R2, P1, P2, Q = cv2.stereoRectify(K1, D1, K2, D2, (1920,1080), R, T)
m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, CV_32FC1)
rect = cv2.remap(img, m1[0], m1[1], INTER_LINEAR)
```
- 校正后 K：fx=fy=1742.79，cx=860.42，cy=682.29，fxB=9264.9 px·mm（基线 5.31mm）
- 相机位姿：原点，朝 +Z，上 −Y（OpenCV 系）

**验证（三独立方法交叉）**：iRAFT / SIFT / SGBM 三者视差一致（~100px@近场）→ 几何自洽才可信。任何两方法矛盾即标定有疑。

**真实尺度**：场景距离 ~10cm。1px 视差 = 0.53mm@100mm 深度。组织厚度 2-8mm = 4-15px 视差，深度可分辨。

---

## 3. 深度重建

**输入**：度量校正左右目对
**输出**：depth (H,W) float mm，`depth = fxB / disp`

| 项 | 值 |
|---|---|
| 引擎 | iRAFT-Stereo（`iraftstereo_rvc.pth`，context_norm='instance'，iters=32） |
| 有效率 | ~90-100%（官方几何下近场） |
| 精度 | ~0.5mm@10cm；1px 视差≈0.53mm |
| 官方备选 | SuPer README 的 RAFT-Stereo 官方权重（batch norm）——本场景下未见更优 |

**组织深度特性**：组织表面湿润反光 → 偶发视差坍缩（读成台面/远处假值），静态下用中位高度场 + 邻域 IDW 平滑压制。

---

## 4. 语义分割（组织/台面/器械）

**方法**：GroundingDINO 多提示词检测框 → SAM2.1 hiera_large 图分割 → 重叠去重 → **人工逐块标注语义校准**。

- 提示词组合：`"surgical instrument. tissue. surface."` / `"meat. tissue. instrument."` / `"tool. gripper. tissue."`，合并去重叠（IoU>80% 弃小）
- SAM2 预测：`box=..., multimask_output=False`

**grasp5 官方系标注结果**：
| 块 | 语义 |
|---|---|
| 黄（surface 最大块，96.9 万 px） | **组织**（纯） |
| 紫（surface 次块，93 万 px） | **台面**（部分含背景） |
| 红（instrument） | 器械 |

**关键教训**：SAM2 "pink surface" 类提示词在该场景把台面框成组织（grasp1/grasp5 语义倒置），**必须以人工标注校准**；且每换一次校正几何必须重新标注（旧系 mask 不可迁移）。

---

## 5. 台面识别

### 5a. 台面平面（几何拟合，三种方法交叉）
| 方法 | 实现 | 结果 |
|---|---|---|
| 逆深度 IRLS（同学 fit_ground_plane） | 1/z = β₁x + β₂y + β₃，Huber 迭代，30 iter | P50=1.4mm |
| 近台面点 IRLS（<0.9m） | 同上，但只用可信近带点 | 法向朝上 ✓ |
| 3D RANSAC（同学 GroundFinder） | Open3D segment_plane，阈值 40mm（10mm 对双目噪声太紧） | n≈[0.17,−0.90,0.41] 与 IRLS 一致 ✓ |

**约束**：平面法向应以竖直为主（|n_y|≈0.85-0.9）；取点带若深度恒定（组织周边远带）会退化出任意坡面——用近带 + 平坦度约束。

### 5b. 台面 mask（几何类）
主导平面拟合后：`台面 = 平面距离<3mm ∩ 深度有效 ∩ 非组织 ∩ 非器械`
grasp5：台面 194 万 px 落在 ±5mm（全场景高度分布平台峰在 0-50mm 直方图验证阈值）。

---

## 6. 组织体构建（同学管线 build_super_bodies_from_first_frame）

**输入**：首帧 RGB + 深度(m) + tissue_mask + ground_mask + K
**输出**：tissue.json（粒子+高斯+X_WB）、ground.json（平面）、build_metadata.json

### 核心步骤
1. **反投影**：mask ∩ 有效深度 → 3D 点（voxel 1.5mm 降采样）
2. **台面平面**：ground mask 点 → 逆深度 IRLS（=§5a）→ 归一化 (n,d)，法向朝组织
3. **mask 约束网格**：脚印网格 = 组织 mask 每像素视线与平面求交（t∈[0.1,2]m）→ 平面局部坐标 → **网格单元投影回图像须在 mask 内**（close_to_surface 距离闸门，稀疏深度需放大）
4. **高度场**：组织表面点高度 h=n·X+d → IDW 插值（k=8 近邻，w=1/(r+ε)）→ 高斯平滑
5. **分层粒子**：X(x,y,l)=X_plane(x,y)+l·n，r≤l≤h−r，层步 2r
6. **高斯表面**（可选）：组织表面点训练 3DGS 600 iter

### grasp5 最终参数
```
--particle-radius 0.0005（0.5mm，薄片用细粒子）
--tissue-thickness 0.02   --minimum-tissue-thickness 0.0008
--height-smoothing-sigma 2.0   --grid-max-distance-mult 1e5（稀疏深度全填）
```
结果：19,550 粒子，3,890 脚印格，厚 0.8-14mm（P50≈5mm）。

### 可视化替代
组织厚度 < 1cm 时点云旋转闪烁 → **高度场三角网格**（顶面 2mm 网格 + 底面台面 + 边界），4,480 顶点连续曲面。

---

## 7. 验证闭环（每步必须）

| 验证 | 方法 | grasp5 实测 |
|---|---|---|
| 校正质量 | SIFT y 差 <1px | 0.7px ✓ |
| 尺度自洽 | iRAFT/SIFT/SGBM 视差一致 | ~100px 一致 ✓ |
| 平面正确 | 近带法向朝上 + 残差小 | 1.4mm ✓ |
| 组织覆盖 | 粒子投影 vs 原图叠加（像素级） | 用户确认"准" ✓ |
| 空间关系 | 底面透视网格 + 台面坐标系轴 | 倾斜台面可见 ✓ |

---

## 8. 交付格式（PGND 输入）

```
tissue_particles_fXXXX.npz:
  xyz      (N,3) float32   粒子坐标，相机系（米）
  plane_n  (3,)            台面平面法向
  plane_d  ()              台面平面偏移
PLY: 点云（或网格）供可视化/导入
```

**PGND 对齐**：其 traj.npz 用 `xyz (T,N,3)`；台面坐标系（原点=组织落点、Z=法向）可做规范化。

---

## 9. 遗留问题与动态扩展点

1. **深度**：iRAFT 对反光组织偶发失败 → 时间中位数（静止窗口）可消；动态则需跟踪一致性
2. **分割**：每几何一标 → 首帧标定后跟踪段沿用（器械运动处用 mask 传播/时序修补）
3. **动态追踪**：同学 Embodied Gaussians 系统（SuPer 风格）思路 = 首帧静态构建（本文档）→ 语义感知 ICP/ARAP 逐帧跟踪 → 时间上规避器械遮挡、融合多帧补全
4. 静态方法的所有中间产物（校正图/深度/mask/平面/粒子）即动态系统的初始化输入
