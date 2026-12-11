# RAL 多物体旋转目标扩充实验

本轮使用 12 个训练物体和新的随机种子。读取此前物理验收的 30 个状态，追加三轮随机位置与姿态和三轮由真实抓取成功经验出发的逆向扰动。每轮最多增加 12 个状态。没有成功父状态的物体继续按普通随机放置记录。标签由 SR5 + GraspNet 实际执行产生，Top-10 候选上限保持一致。双指夹持、至少 8 cm 抬升、1 s 无外部支撑保持和相对滑移条件沿用已有验收规则。 [配置](../config/rotation_expanded_3090.json) · [扩充库](../runs/m2_rotation_expanded_01/BANK.json)

旋转项取物体当前姿态到同物体成功经验的最短 SO(3) 测地角，除以 20° 归一化，并考虑已验证的几何对称性。物体在桌面的绝对位置不进入经验距离。末端接近项使用夹爪与物体间距离改善，运行范围仅用于安全约束。验证时平移 12 cm 和 8 cm、保持姿态不变，旋转距离仍为 0。旋转 40° 对应归一化距离 2。进入已知姿态邻域只影响奖励和诊断，实际抬升与保持决定抓取成功。

数据追加和训练分别保存。第二轮随机物理验收完成后冻结前缀库，训练在同一批物体上开始。后续新状态只在完整 PPO 更新之间并入，按状态快照哈希与场景槽位去重，保留最初的正负标签和证据。UNKNOWN 不进入困难起点采样。并入的原始库内容用哈希记录，各更新断点同时保存模型、Adam 状态、随机数状态和已并入的经验。

首轮 12 个新初态中，随机放置的番茄罐在第 2 个候选实际成功，保持期间最低抬升 11.72 cm，相对滑移 1.86 mm，已目视检查视频。 [首轮物理记录](../runs/m2_rotation_expanded_01/bank_000/result.json) · [番茄罐成功视频](media/M2_RANDOM_TOMATO_CAN_SUCCESS.mp4)

本轮数据采集和抓取验收使用已验证的 CPU PhysX 接触路径，PPO 网络更新使用 RTX 3090。CUDA PhysX 的 512 场景已知轨迹通过保持诊断，每控制步一次 DLS 时为 958 环境控制步/s。这项 GPU 回放是独立吞吐验证。 [CUDA 回放和 MuJoCo 对照](MUJOCO_ISAAC_PORT_CN.md)

## 扩充训练的起点和首轮更新

两批新增物理验证结束后，冻结库为 54 个状态，含 8 个实际抓取成功、44 个直接失败和 2 个未知。共享 PPO 为 12 个有已验证困难起点的物体使用同一网络。首轮源场景到 12 个目标槽位的物体状态最大绝对误差为 `3.58e-7`，9/12 机械臂到达接触前目标位。 [训练启动库](../runs/m2_rotation_expanded_01/BANK_TRAIN_START.json) · [首轮状态恢复及接近审计](../runs/m3_rotation_expanded_01/ppo_0001/reset_audit.json) · [试验配置](../runs/m3_rotation_expanded_01/RUN_CONFIG.json)

首轮实际完成 1 次 CUDA PPO 更新，保存 384 条状态转移，其中实际施加的非零策略动作 288 个，策略参数 L2 变化 0.24677。完成 41 次物理抓取候选验证，12 个困难初态为 0 恢复成功、9 失败、3 未知。2 个回合实际改变了物体位姿。泡沫砖在约 1.33 cm 平移的同时旋转了 11.57°，该回合仍未取得满足筛选条件的抓取候选。初始有同类成功经验的物体，首轮平均朝向改善 0.76°。 [真实更新日志](../runs/m3_rotation_expanded_01/PPO_LOG.json) · [逐回合结果](../runs/m3_rotation_expanded_01/ppo_0001/episode.json) · [首轮断点](../runs/m3_rotation_expanded_01/ppo_0001/policy.pt)

第三批物理验收后，累计 66 个状态，包括 10 个实际抓取成功、54 个直接失败、2 个未知。新增的 2 个成功与 10 个失败已在第二次 PPO 更新开始前并入。正在继续进行剩余数据采集与计划的 8 次 PPO 更新。 [第二次更新的库合并记录](../runs/m3_rotation_expanded_01/ppo_0002/BANK_FEED.json) · [训练看板](http://180.201.19.94:8773/?run=m3_rotation_expanded_01)

```bash
cd /data/GOMP_Reproduction/SRNew/RAL_Isaac
runs="$PWD/isaac/runs"
stamp="$(date +%Y%m%d_%H%M%S)"
./isaac/run_3090.sh recover --settings "$PWD/isaac/config/rotation_expanded_3090.json" \
  --bank "$runs/m2_rotation_expanded_01/BANK_TRAIN_START.json" \
  --bank-feed "$runs/m2_rotation_expanded_01/BANK.json" \
  --objective mujoco_orientation --methods ppo --updates 8 --horizon 32 \
  --out "$runs/m3_rotation_expanded_$stamp"
```
