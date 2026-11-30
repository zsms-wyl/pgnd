# Biomech v0：无泄漏评估与最小准静态薄片

这里是与现有 PGND 主链隔离的新实现，目标是逐步建立：

1. 只输入历史组织状态和未来器械控制的预测协议；
2. 按完整动作切分的系统辨识与测试；
3. 表面网格上的准静态物理求解器；
4. 后续可微参数辨识、视觉参数网络和受约束残差。

当前 `QuasiStaticShell` 包含：

- 边长相对变化构成的膜能；
- 位移场离散 Laplacian 构成的弯曲代理；
- 每顶点可加权的软附着；
- 带滞回的接近/粘连/滑移/释放状态机；
- 粘连时的完整运动学约束，以及滑移时的法向强、切向弱约束；
- 三角面翻转检查。

它还不是完整 PhysTwin 复现，也不是完整生物力学模型。当前明确缺少：真实二面角弯曲、
双夹爪单边接触、库仑摩擦、动力学和真实数据的表面网格适配。

## 快速验证

```bash
conda activate pgnd
cd /home/jwshan/hsieh_codes/wyl/pgnd_clean
python -m unittest tests.test_biomech -v
python -m biomech.scripts.run_synthetic --out /tmp/biomech_synthetic.json
python -m biomech.scripts.audit_grasp5_surface
python -m biomech.scripts.audit_grasp5_contact
python -m biomech.scripts.audit_grasp1_actions
python -m biomech.scripts.run_grasp5_pilot --out /tmp/grasp5_biomech_pilot.json
```

合成脚本会比较静止、恒速和物理预测。GT 只由 `ForecastTargets` 持有，预测器只收到
`ForecastInputs(history, future_controls)`，因此评估接口不会把未来组织状态传入模型。

`audit_grasp5_surface` 直接读取 `surf_columns.npz` 的真实可见表面，不经过 v13 的伪体积
粒子。它只用首帧建立拓扑；首帧不可见列会被删除，后续缺测仅前向冻结，不使用未来帧
回填当前帧。默认还会用 5 mm/采样步的因果跳变门拒绝追踪尖刺，被拒绝的点会在
`observed` 中明确标为 false，而不是伪装成 GT。grasp5 是一段连续操作，因此这里只能做
接线和同场景辨识，不能声称跨操作泛化。

`run_grasp5_pilot` 是未拟合真实数据 smoke test：它只用接触时刻的组织状态、未来器械
尖端位移和固定物理参数预测短期组织形变。未来组织轨迹只交给评估器。当前接触仍是
完全粘连近似，所以结果用于暴露下一处模型缺口，不用于报告最终性能。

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
