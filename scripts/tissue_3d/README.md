# 组织 3D 提取管线 (Tissue 3D Extraction)

从内窥镜双目视频重建"台面上组织"的 3D 结构，作为 PGND 物理预测输入。
方法体系文档: `docs/METHOD_静态组织3D提取.md`

## 管线流程
1. **数据提取** `grasp5_extract_all.py` — ROS bag → 左右目帧对 + 时间戳 + 关节状态
2. **几何标定** `grasp5_rectify_depth.py` + `calib/camera_matrices.yaml` — 官方标定 stereoRectify 度量校正 + iRAFT 深度
3. **语义分割** `grasp5_single_sam2.py` / `grasp5_official_sam2_multilabel.py` — GroundingDINO + SAM2 分割
4. **组织体构建** `build_super_bodies_from_first_frame(1).py` (同学管线原版) / `build_super_bodies_grasp1_fullfill.py` (全填充变体)
5. **可视化验证** `gen_tissue_mesh_grasp5.py` / `gen_tissue_viewer_3d.py` / `gen_pgnd_style_render.py` / `gen_plane_overlay.py` / `gen_tissue_outline.py` / `gen_tissue_camview.py` / `publish_viewer.py`

## 关键
- 必须用官方相机标定（错误标定会导致尺度错 ~5 倍）
- 组织/台面/器械语义需人工逐块标注校准
- 组织通常为 2-8mm 薄片，用 0.5mm 粒子半径
