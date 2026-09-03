# 周报 (2026-08-21 ~ 2026-08-28)

## 核心进展：校验数据集（rectification、metric 尺度、多深度源交叉验证全部量化）；在现有深度上完成组织 3D 包络计算与 PGND 式网格取点。

---

## 一、双目深度几何体检（Phase 0）

### 1.1 方法：SIFT 特征匹配作为独立几何裁判

不依赖任何深度网络，用左右图的 SIFT 特征匹配得到**独立几何视差** d_sift，对深度管线做三项验证：

- **A. Rectification 检查**：对应点纵坐标差（已校正应 <1px）
- **B. Metric 尺度校验**：d_sift vs 深度图反推视差 fxB/Z 的回归斜率（=1 说明尺度正确）
- **C. 帧间漂移量化**：同一批远场像素在各帧的深度变化

### 1.2 Rectification：✅ 通过

4 个测试帧（1140/1500/2280/3000）基础矩阵 F 均为已校正形式（对极线水平），对应点 y 差：

| 帧 | y 差 median | y 差 P90 |
|----|------------|----------|
| 1140 | 0.54px | 1.56px |
| 1500 | 0.29px | 0.67px |
| 2280 | 0.58px | 1.11px |
| 3000 | 0.28px | 0.91px |

**结论：图像已是校正对，SuPer 标定（fx=864.96、基线 5mm、848×480）在 grasp1 上成立。** 此前"61mm 深度互差"悬案不是 rectification 导致的。

![图1 帧1140 立体匹配可视化（绿线=y差<1px，红线=不满足）](WEEKLY_REPORT_2026-08-28_assets/fig2_stereo_epipolar.jpg)

### 1.3 Metric 尺度：✅ 静态帧通过，漂移被首次量化

| 帧 | 实测视差回归斜率 | 隐含 fxB | 理论 fxB=4324.8 |
|----|-----------------|----------|----------------|
| 1140 | **0.994** | 4298 | 99.4% ✅ |
| 1500 | **0.992** | 4289 | 99.2% ✅ |
| 2280 | 0.782 | 3381 | 78% ⚠️ |
| 3000 | 0.891 | 3855 | 89% ⚠️ |

组织区域内的视差误差（帧 1140 组织 mask 内）：**median 0.22px（≈1.2mm@150mm），P90 0.70px**。静态帧深度尺度可信；2280/3000 帧存在 ~10-22% 的逐帧偏差——即此前"帧间尺度漂移 MAD=113mm"的量化证据，说明**逐帧网络深度不能直接用，时间中位数是必要的**（与既有结论一致）。

### 1.4 三个深度源质量对比（近场 80-400mm，SIFT 裁判）

| 深度源 | 视差误差 median | 偏差 | 有效像素 |
|--------|----------------|------|---------|
| 现有 depth（SGBM 3904 帧 + RAFT-middlebury 300 帧） | 0.5-3.0px（≈3-17mm@150mm） | 帧间漂移 | 31% |
| depth_sgbm（备份） | 1.3px，偏差 -1.1~-1.3px | 系统性偏近 | 36% |
| **iRAFT-Stereo（RVC 权重，本地已有）** | **0.5-0.9px（≈3-5mm）** | 最小 | **87%** |

- iRAFT 在现有深度最差的帧（2280：2.98px）上给出 0.60px——**iRAFT 明显优于现有深度且覆盖密度 2.8 倍**
- 两旧源互差 P50=19-30mm（验证了上周"61mm 深度分歧"的结论）
- 远场（>1m）深度存在 1/16px 视差量化台阶（2m 处一步 ≈900mm 深度差）——**远场深度只有分类意义，台面平面必须靠时间中位数+平面拟合，不能直接信单帧**
- FoundationStereo（ViT-large）权重已从 HuggingFace 官方作者镜像就位（343MB，Google Drive 配额限制绕行），**未测试**——按当前决策先专注包络，作为后续升级选项

---

## 二、组织 3D 包络与 PGND 式网格取点

### 2.1 包络几何（`gen_tissue_envelope_v2.py`）

沿用既有设计，新增纹理顶点色与双格式导出：

- **前表面**：1140-1260 静态窗时间中位数深度反投影 + 深度跳变断边三角化（32,804 顶点）
- **底面**：台面平面（组织边界+外围环 RANSAC，残差 P50=11.5mm）
- **侧壁**：画面边缘顶点沿视线延伸到台面（视锥切割，对应"组织大面积伸出画面"）；非边缘顶点沿台面法向投影
- **顶点色**：前表面=时间中位数 RGB（去反光闪烁），底面/侧壁压暗
- 输出：闭合网格（0 开边）`tissue_envelope_v2.ply/.glb`（PLY 顶点色稳定，GLB 供 Babylon 查看）

### 2.2 包络内均匀网格取点（仿 PGND 粒子采样）

- 15mm 均匀 3D 网格，34.8M 候选点 → 包络内 **635,651 点**（1.8%）
- 内部判据用包络的解析结构（每像素视锥柱体），与光线奇偶法交叉验证一致率 98.4%
- 纯点云、统一浅灰、无表面网格：`tissue_envelope_gridpoints_15mm.ply`

![图2 包络内网格点四视角（front/side/top/diag，15mm 间距，635k 点）](WEEKLY_REPORT_2026-08-28_assets/fig3_gridpoints_views.jpg)

![图3 前表面 3cm 薄层点（80k 点，"组织本体"形态参考）](WEEKLY_REPORT_2026-08-28_assets/fig4_thinlayer_views.jpg)

---

## 三、重要发现：SAM2 组织 mask 混入了幕布背景

### 3.1 场景语义（导师确认）

> 研究者用幕布搭景，生物组织平放在台面上，手术机械臂夹爪抓取组织观察形变。

### 3.2 数据证据

按此语义重新解读数据，mask_tissue（帧 1200）存在问题：

| 深度带 | 占 mask 比例 | 解读 |
|--------|-------------|------|
| >2.5m | 36.0% | **幕布背景（不是组织）** |
| 1.5-2.5m | 28.7% | 幕布背景 |
| 100-400mm | 14.6% | 台面+组织候选区 |

mask 覆盖画面 81.4%、深度跨度 0.2-2.3m——**SAM2 把幕布误分为组织**（幕布纹理与组织相似）。这也解释了上周"组织区域深度统计异常"和包络厚度 P50=323mm 的疑问：底面平面拟合被幕布点污染。

### 3.3 近带连通域分析（候选组织区域）

![图4 近带(100-400mm)前 6 连通域标注（紫描边=器械 mask，白线=原 tissue mask）](WEEKLY_REPORT_2026-08-28_assets/fig5_near_components.jpg)

| 域 | 面积 | 位置 | 深度 P50 |
|----|------|------|---------|
| 1 | 18,145px | 右侧，列567-839 | 220mm |
| 2 | 4,940px | 中部 | 270mm |
| 3 | 4,896px | 中上 | 183mm |
| 4-6 | 1.5k/0.8k/0.6k px | 中下 | 214-341mm |

组织可能被夹爪分割成多个域（紫色轮廓为器械 mask），**待导师在图上确认哪些域是组织**，之后用修正 mask 重建包络（底面=台面平面即可名正言顺，厚度应回到数厘米量级）。

![图5 场景诊断（左=RGB 帧1200，右=时间中位数深度彩图+mask轮廓）](WEEKLY_REPORT_2026-08-28_assets/fig1_scene_depth.png)

---

## 四、可视化产物清单（本周期新增）

| 文件 | 内容 |
|------|------|
| `experiments/log/mvp/tissue_envelope_v2.ply/.glb/.npz` | 闭合包络（纹理顶点色，65,608 顶点） |
| `experiments/log/mvp/tissue_envelope_gridpoints_15mm.ply` | 包络内 635k 均匀网格点（纯点云） |
| `experiments/log/mvp/scene_diagnose_1200.png` | 场景诊断（RGB+深度+mask 轮廓） |
| `experiments/log/mvp/near_components_1200.jpg` | 近带连通域标注 |
| `experiments/log/mvp/video/tissue_envelope_gridpoints_15mm_views.jpg` | 网格点四视角 |
| `experiments/log/mvp/video/tissue_thinlayer_views.jpg` | 前表面 3cm 薄层四视角 |

脚本（pgnd_fresh/experiments/scripts/）：`phase0_stereo_check.py`、`phase0_nearfield_check.py`、`phase0_drift_check.py`、`phase0_iraft_test.py`、`gen_tissue_envelope_v2.py`、`gen_tissue_gridpoints.py`

---

## 五、下一步计划

1. **确认组织连通域** → 修正 mask（组织 = 近带 ∩ 导师确认的域，或重新 SAM2 提示）→ 重建包络与网格点（预期：厚度数厘米、包络贴合台面）
2. **深度源升级**（可选）：全 4204 帧 iRAFT 重生成（已验证优于现有深度 3-6 倍误差、2.8 倍覆盖率；约 2-3 小时 GPU），或测试已就位的 FoundationStereo
3. **轨迹线**：修正 mask 后重跑数据链（pcd 阶段曾崩溃）→ 组织粒子轨迹 → PGND 训练
4. **包络应用**：网格点作为 PGND 粒子/查询点（同源反投影，规避 KNN 绑定问题）

---

## 附：关键路径

- 干净仓库：`~/hsieh_codes/wyl/pgnd_fresh`（本周期脚本在 `experiments/scripts/phase0_*.py`、`gen_tissue_*.py`）
- 数据/日志：`experiments/log/` → 机械盘 `/tank/jwshan/pgnd_clean/log`（两边 symlink）
- iRAFT 权重（本地已有）：`pgnd_clean/weights/raft_stereo/iraftstereo_rvc.pth`
- FoundationStereo：`pgnd_fresh/third-party/FoundationStereo`（权重 `pretrained_models/23-51-11/`，来自 HF 镜像）
