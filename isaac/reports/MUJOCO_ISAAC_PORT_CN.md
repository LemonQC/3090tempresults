# RAL MuJoCo 到 Isaac 的损失与 GPU 移植核对

参考目录为 `/data/RAL/RAL_MuJoCo`。其中当前 RAL 动态经验源入口 `scripts/ral_dynamic_orientation.py` 与首次阅读的 `/data/RAL/tempresults/scripts/ral_dynamic_orientation.py` 的 SHA-256 相同，为 `ac2e02829bccbc974f1775b86442361b4cf39b9cca5cfd6fc96e0121bf0ccf4f`。复核的运行配置为 `outputs/ral_dynamic_expanded_large_e2048_v1/config.json` 的 `orientation_simple_v3`。旧目录也包含 GOMP、CORN 和其他实验，以下仅对照 RAL 动态经验入口。

## 优化目标

| 项目 | MuJoCo `orientation_simple_v3` | Isaac 初始 pilot | Isaac `mujoco_orientation` |
| --- | --- | --- | --- |
| Actor | 裁剪 PPO，ε=0.2 | 裁剪 PPO，ε=0.2 | 裁剪 PPO，ε=0.2 |
| Critic | 实际系数 0.25 × MSE | 系数 1.0，价值裁剪 | 系数 0.25 × MSE，无价值裁剪 |
| 熵 | 系数 0.002，tanh 前 Gaussian 熵 | 系数 0.002，动作变换后的熵 | 系数 0.002，tanh 前 Gaussian 熵 |
| 经验奖励 | 旋转测地角 / 20°，奖励系数 0.35，增量裁剪 ±2 | 平移和旋转组合，系数 0.35，增量裁剪 ±1 | 旋转测地角 / 20°，基于物体对称性，系数 0.35，增量裁剪 ±2 |
| 接近奖励 | 指尖中点到物体几何中心的距离增量，系数 0.4 | 无 | 指尖中点到物体包围盒中心的距离增量，系数 0.4 |
| 实际抓取奖励 | +10 | +10 | +10 |
| 近已知姿态终止 | 15° 内满足该脚本的稳定接触条件时可给 +3 并记为代理恢复 | 无 | 无 |

两套 Isaac 配置都按实际动作的 tanh 变换计算策略概率。对齐配置保留 Isaac PointNet、场景控制和真抓取判据，便于单独检查训练目标变化。条件满足后的真实成功必须有物理抓取证据。MuJoCo 历史日志中，181 次实际抓取验证记录包含 23 个真实成功、130 个失败和 28 个未知。姿态代理统计单列。

Isaac 对齐配置用相同首轮冻结库完成 1 次 CUDA PPO 更新、120 条策略转移、32 次物理候选验证，物理恢复 0/5。Critic MSE 为 0.01205，策略参数 L2 变化 0.32528，平均接近项为 -0.00258，实际抓取奖励总和为 0。该试验验证了移植路径，样本量不足以判断新旧目标的效果差异。 [对齐配置](../runs/m3_mujoco_objective_01/RUN_CONFIG.json) · [逐更新真实记录](../runs/m3_mujoco_objective_01/PPO_LOG.json) · [逐步奖励分量](../runs/m3_mujoco_objective_01/ppo_0001/reward_components.npz)

## GPU 迁移核查

MuJoCo 历史运行每次更新采 2048 × 32 = 65,536 条转移，`orientation_simple_v3` 记录的整轮滚动吞吐中位数为 4,083 条转移/s。Isaac 初始 pilot 每次更新是 5 × 24 = 120 条转移，CPU PhysX 推进和同步抓取验证占主要时间，GPU 跑渲染、GraspNet 及 PPO 网络。原生 GPU 审计使用同一成功糖盒场景和同一批实际动作，在已有 RTX 3090 上运行，摄像头在该吞吐审计中关闭。每个 GPU 控制步推进 48 次 PhysX 子步。吞吐与接触结果均标记为已知动作回放诊断。

首轮 GPU 检查发现 CPU 保存的物体和机器人根状态是世界坐标，场景原点为 `(2.5, -1.25, 0)`。直接将存档根位置加到 GPU 场景原点会使物体偏离桌面。修正为先扣除 CPU 源原点，再按原生视图给每个 GPU 环境绑定自己的原点。初始化和实际推进后均读回 native view，物体、机械臂和接触张量的行按 USD 场景索引核对。错误坐标的回放日志单独留存，排除于性能和物理结论。 [原坐标错误记录](../runs/m0_gpu_sr5_128_04/STOP.json) · [已验证的 CPU 真抓取原记录](../runs/m1_cad_03/direct_000/result.json)

| CUDA 场景数 | DLS 更新频率 | GPU 平均 / 峰值 | GPU 显存峰值 | 环境控制步/s | 同轨迹保持诊断 |
| --- | --- | --- | --- | --- | --- |
| 128 | 每物理子步 | 83.93% / 89% | 4,073 MiB | 273 | 128/128 |
| 512 | 每物理子步 | 94.50% / 98% | 7,207 MiB | 437 | 512/512 |
| 512 | 每控制步 | 93.35% / 96% | 4,349 MiB | 958 | 512/512 |

两次回放的最大世界坐标移交误差为 0.24 µm。512 场景通过一次遍历配置各 SR5 世界锚点，场景初始化约 9.37 s。控制步的 48 次 PhysX 积分保持原配置。GPU 利用率按本机每 250 ms 采样，只统计物理回放开始到结束的窗口。MuJoCo 的 `JointEnv` 将连续 10 个物理子步和接触判定捕获进 Warp CUDA Graph，每次策略动作进行 5 批。Isaac 当前保持逐次 PhysX 提交和较高的 SR5 接触求解设置。GPU 利用率已上升，已测环境控制步吞吐仍低于所列 MuJoCo 训练记录，两者的并行规模和控制实现存在差异。这些回放只测同一已验收轨迹，多物体 PPO 采样器尚未切到 GPU。 [控制步与利用率 CSV](GPU_REPLAY_METRICS.csv) · [128 环境原始 JSON](../runs/m0_gpu_sr5_128_05/summary.json) · [512 环境原始 JSON](../runs/m0_gpu_sr5_512_substep_02/summary.json)

把 DLS 求解移到每个控制步一次，并在该步内保持关节目标后，同一批 512 场景的回放耗时从 209.58 s 降到 95.66 s，吞吐为原来的 2.19 倍。同轨迹保持诊断仍为 512/512。该结果只覆盖冻结糖盒轨迹。 [每控制步求解的原始 JSON](../runs/m0_gpu_sr5_512_control_02/summary.json)

## 可执行命令

```bash
cd /data/GOMP_Reproduction/SRNew/RAL_Isaac
runs="$PWD/isaac/runs"
stamp="$(date +%Y%m%d_%H%M%S)"

./isaac/run_3090.sh recover --bank "$runs/m2_bank_01/BANK.json" \
  --methods ppo --objective mujoco_orientation --updates 1 --horizon 24 \
  --out "$runs/m3_mujoco_objective_$stamp"

./isaac/run_3090.sh gpu-audit --source "$runs/m1_cad_03/direct_000" \
  --worlds 128 --out "$runs/m0_gpu_sr5_128_$stamp"
./isaac/run_3090.sh gpu-audit --source "$runs/m1_cad_03/direct_000" \
  --worlds 512 --dls-mode substep --out "$runs/m0_gpu_sr5_512_substep_$stamp"
./isaac/run_3090.sh gpu-audit --source "$runs/m1_cad_03/direct_000" \
  --worlds 512 --dls-mode control --out "$runs/m0_gpu_sr5_512_control_$stamp"
```
