# Biomech v0：无泄漏评估与最小准静态薄片

这里是与现有 PGND 主链隔离的新实现，目标是逐步建立：

1. 只输入历史组织状态和未来器械控制的预测协议；
2. 按完整动作切分的系统辨识与测试；
3. 表面网格上的准静态物理求解器；
4. 后续可微参数辨识、视觉参数网络和受约束残差。

当前 `QuasiStaticShell` 包含：

- 边长相对变化构成的膜能；
- 相邻三角面二面角构成的薄壳弯曲项（旧 Laplacian 代理仍可用于消融）；
- 每顶点可加权的软附着；
- 独立的接近/粘连/滑移/释放状态机；
- 粘连时的完整运动学约束，以及滑移时的法向强、切向弱约束；
- 三角面翻转检查。

`jaws.py` 另提供两片独立钳口胶囊、由开合控制的间隙、单边防穿透能，
以及从最后一帧已观测组织表面捕获粘连点。滑移状态只弱约束切向运动。
`data/grasp1_geometry.py` 使用现有手眼标定，把真实机器人位姿转到相机 0
坐标系；投影检查表明轴 1 指向钳身、轴 0 是横向开合候选轴。钳口长度、
半径和闭合间隙目前是**可配置的近似值**，缺少 CAD 尺寸，不能称为精确器械几何。

它还不是完整 PhysTwin 复现，也不是已验证的生物力学预测器。当前明确缺少：
精确钳口 CAD、库仑摩擦、动力学，以及可靠的 grasp1 接触区三维表面轨迹。

## 快速验证

```bash
conda activate pgnd
cd /home/jwshan/hsieh_codes/wyl/pgnd_biomech_next
python -m unittest tests.test_biomech -v
python -m biomech.scripts.run_synthetic --out reports/synthetic_dihedral.json
```

grasp1 动作与表面轨迹的质量审计（数据路径不纳入仓库）：

```bash
python -m biomech.scripts.audit_grasp1_surface \
  --robot-dir /home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/data/grasp1_processed/episode_0000/robot \
  --episodes-dir /tank/jwshan/archived_log_data_2026-09-03/grasp1_processed_backup_unionmask/sub_episodes_v_union \
  --hand-eye /home/jwshan/hsieh_codes/wyl/pgnd_clean/_scratch/ext_grasp1_width.npz \
  --out reports/grasp1_action_surface_audit.json
```

当前审计结果是 `fit_ready=false`，**不得启动三动作拟合、一动作留出**：

| 动作 | 原始帧 | 归档窗口局部索引 | 连续可信轨迹 | 夹爪到点云 1% 分位间隙 |
|---|---:|---:|---:|---:|
| 017 | 1626–1652 | 6–32 | 0 / 500 | 147.8 mm |
| 018 | 1674–1683 | 54–63 | 0 / 500 | 108.4 mm |
| 019 | 1710–1721 | 90–101 | 9 / 500 | 92.3 mm |
| 020 | 2231–2241 | 11–21 | 20449 / 65152 | 71.3 mm |

前三段的 `episode_0069` 还存在 `cam_indices` 713 项、`traj.xyz` 500 点的
身份数量不一致。手眼拟合自身的残差中位数约 0.70 mm，器械尖端投影也落在
图像中的钳口处；但该手眼拟合使用了假定的器械轴径，**这些检查不能证明绝对
三维深度正确**。当前钳口和组织的三维估计明显不一致，误差来源可能同时包括
工具深度标定与组织深度／轨迹。
2026 年 8 月的历史周报也记录过 grasp1 两种双目深度在近组织区域中位差
约 61 mm。现有原始双目影像用 SGBM 和 RAFT-Stereo 做了有限抽样，尚未得到
足以替代这些轨迹的可信接触区深度。

准静态能量只决定参数的**比值**：所有能量系数同时乘同一个正数，平衡形状
不变。因此将来做低维辨识时必须固定膜项尺度为 1，再拟合弯曲、附着、接触
与碰撞的相对强度，不能声称识别出绝对材料刚度。

合成脚本会比较静止、恒速和物理预测。GT 只由 `ForecastTargets` 持有，预测器只收到
`ForecastInputs(history, future_controls)`，因此评估接口不会把未来组织状态传入模型。

`audit_grasp5_surface` 直接读取 `surf_columns.npz` 的真实可见表面，不经过 v13 的伪体积
粒子。它只用首帧建立拓扑；首帧不可见列会被删除，后续缺测仅前向冻结，不使用未来帧
回填当前帧。默认还会用 5 mm/采样步的因果跳变门拒绝追踪尖刺，被拒绝的点会在
`observed` 中明确标为 false，而不是伪装成 GT。grasp5 是一段连续操作，因此这里只能做
接线和同场景辨识，不能声称跨操作泛化。

`run_grasp5_pilot` 是未拟合真实数据 smoke test：它只用接触时刻的组织状态、未来器械
尖端位移和固定物理参数预测短期组织形变。未来组织轨迹只交给评估器。当前接触仍是
完全粘连近似，**尚未接入新的双夹爪模型**，所以结果用于暴露下一处模型缺口，
不用于报告最终性能。grasp5 没有可靠的完整夹爪位姿，不能直接测试双夹爪几何。

`audit_grasp5_contact` 使用 `_scratch/jaw_seq.npz` 中的原始钳口角度，建立
`free → near → stick/slip → released` 状态序列。已有 `tool_feat_seq.npz` 的开合列与
原始 jaw 不同步，只能保留作历史兼容，不能再用于接触判定。

`audit_grasp1_actions` 直接读取 4204 帧机器人位姿，按连续显著运动切分完整动作，并只对
夹持中的动作生成 leave-one-action-out。动作切分不再使用重叠视频窗口作为独立样本。

## 接入真实数据前的门槛

- 合成牵拉方向和幅值正确；
- 无三角面翻转和数值发散；
- 增强软附着时远场位移应单调减小；
- 按完整动作建立 leave-one-action-out 切分；
- 只评价真实表面，不把复制生成的内部粒子当作组织 GT。
