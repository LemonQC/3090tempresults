# RAL 推抓 3090 实验报告

截至 2026-12-10。任务书对应仓库提交 `916abb259e348756dcbe4c055f037c7a260c2f72`，本机分支 `ral-isaac-3090`。直接抓取已经取得仿真物理成功。困难初态的连续推抓恢复尚无成功证据，当前结果不能支持动态经验或逆向课程提高恢复率。 [任务书](../RAL_CODEX_IMPLEMENTATION_CN.md) · [原始指标索引](PILOT_SCORECARD.json)

| 阶段 | 当前验收 |
| --- | --- |
| M0 本机兼容、官方资产保留 | PASS，扩展正式训练资产待验收 |
| M1 SR5 + GraspNet 物理直接抓取 | PASS，六物体 pilot |
| M2 物理经验与逆向起点 | PASS，三档扰动 pilot |
| M3 共享 PPO 更新与恢复 | 更新和续训 PASS，真实恢复 FAIL |
| M4 统一基线 | 直接、几何、随机、标准 PPO pilot 已完成，论文规模 NOT_RUN |

## M0 环境和资产

3090 复用 SRNew 的 Isaac Sim 5.0.0.0、Isaac Lab 2.2.1（核心包 0.46.2，源码提交 `e4d644f2b1ffccd184b909e8d65a83d86847a6ea`）、Python 3.11.18、PyTorch 2.7.0+cu128 与 RSL-RL 3.0.1。GOMP 本地源提交记录为 `a7f1b99f1e87e9562246f856b77ad939a95cce92`。未新建环境、升级驱动或与 4090 同步。运行时 GPU 为 RTX 3090 24 GiB，数据盘约 2.9 TB 可用。GraspNet 使用已有 Python 3.10 CUDA 环境子进程，通过点云和候选矩阵 IPC 与 Isaac 通信。SR5 接触、控制和抓取验收走 CPU PhysX，RTX 渲染、GraspNet、PPO 模型更新走 CUDA。GPU 资产落体结果与 SR5/PPO 的训练吞吐分开统计。 [运行时文件哈希](RUNTIME_HASHES.json)

原生 GOMP 86 个 ID、原 USD 和原尺度全部保留，其中 66 train、20 unseen。通过官方 YCB 扫描目录复用或转换 68 个新增真实物体网格，预备清单为 **154 个**（102 train、52 unseen）。按 YCB 实物 ID 去除与 GOMP 重合的 11 个身份，同系列和部分归一化几何近邻分组，入库前固定划分。计时器的下载归档缺少预期网格文件，保留源失败记录。新增网格保留米制尺寸，新转换件用凸包碰撞和估计质量。部分经过简化的 USD 无原材质，仅用于当前兼容性与几何准备。 [YCB 官方模型](https://ycb-benchmarks.s3.amazonaws.com/index.html) · [来源审计](../runs/assets_ycb_3090/SOURCE_AUDIT.json)

单次 GPU PhysX 落体运行覆盖 154 个场景，144/154 通过最终 0.5 s 连续稳定窗口。原生 GOMP 为 82/86，新增为 62/68。失败包含芥末瓶 `gomp_seen_004`，最终角速度 0.2754 rad/s，仍留在清单。新增通过数里 train 为 33，少于正式要求的 34。独立 USD 加载器没有解析 4 个官方远程包装引用，切换现有 Isaac 解析器后几何筛查加载了全部 154 件，比较 5,304 对并标记 26 对待核实近邻。154 是已加载的预备清单。正式 139 物体训练集还需完成稳定性与身份验收。128/512 个 SR5 并行接触、同后端接触一致性和大规模训练吞吐尚未验证。 [GPU 资产原始结果](../runs/m0_gpu_asset_audit_01/summary.json) · [跨划分几何审计](../runs/m0_kit_shape_audit_01/CROSS_SPLIT_GEOMETRY.json)

## M1 SR5 与 GraspNet

本机 SR5 装配包含六轴和 PGIA 双指，80 mm 名义开度，抓取候选范围为 12–73 mm，包含执行器净空。保留 Isaac 当前 TCP、关节限位和安全接触回调。手眼和外部相机均保留，外部仿真投影视轴约向下 43°，现有实机外参未校准。MuJoCo 标定合同已导出并与 Isaac 区分，两者 home 第六轴约相差 90°。腕部采用当前 Isaac 装配的 `ral_optical` 坐标，真实硬件安装方向还需实测。原生 PhysX TCP 与 URDF FK 的开场最大误差为 0.36 µm / 0.47 µrad。候选的姿态映射、预抓和接近 IK、实际夹爪开度和控制误差在各尝试轨迹里保留。 [旧装配标定](../runs/m0_mujoco_sr5_contract.json) · [仿真外部相机实测](../runs/m1_rgbd_01/runtime_external_camera_geometry.json)

固定六物体、六个初态。三种输入的场景物体根状态、机器人关节、夹爪和 TCP 初值逐项最大绝对差为 0。GraspNet 使用已有 6D 权重，候选预算每场景最高 10。成功要求实际双指夹持，每个保持采样点均无外部支撑，抬升至少 8 cm 并保持至少 1 s，相对平移漂移 ≤12 mm、转动漂移 ≤15°。每次尝试由同状态恢复，保存返回的 native PhysX 读回误差和实际接触。没有调用 GOMP 的目标姿态重置、Graspability Field 或 SE(3)-DiF。

| 直接抓取输入 | 总初态 | 成功 | 失败 | 未知 | 物理候选执行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAD 网格点云，腕部光学坐标 | 6 | 2 | 3 | 1 | 23 |
| 腕部与外部深度融合点云 | 6 | 1 | 4 | 1 | 23 |
| CAD 共享点云，腕部与外部坐标交错候选 | 6 | 2 | 3 | 1 | 25 |

对各输入分开计数。双 RGB-D 的 GraspNet 输入为两相机深度重建点云，外部深度参与候选生成；RGB 图像用于保存观测和视频。新方法的视觉 PPO 尚未训练。CAD 成功为糖盒第 2 名、异形物第 8 名，保持期间最低抬升 11.21 cm、11.71 cm。双 RGB-D 异形物第 3 名成功，保持期间最低抬升 10.69 cm。目视检查了糖盒同初态的成功和抬升失败，以及异形物的双相机抓取。失败包括无合法候选、跟踪误差、闭合阶段无双指接触、保持失败，明胶盒初态未稳定并归为 UNKNOWN。Top-1 三组均 0/6，Top-3 三组均 1/6。 [逐初态 CSV](DIRECT_PHYSICAL_STATES.csv) · [逐候选 CSV](DIRECT_PHYSICAL_ATTEMPTS.csv) · [成功失败视频对照](media/M1_CONTACT_SHEET.jpg)

## M2 真实经验与逆向状态

首轮合并 6 个典型初态、6 个随机 6DoF 落稳初态和 6 个逆向轮初态，得到 **B+ 5、B− 11、B? 2**。B+ 按物体、5 mm 距离和考虑几何对称性的 5° 角距去重后仍为 5 个。逆向轮中实际有成功父状态的物体两个，糖盒重新验证为失败，异形物维持直接成功。该轮其他无父状态物体记作普通落稳数据。每个成功由实际执行支撑，每个负例指当前执行器和预算下失败，UNKNOWN 保留。Unseen 物体未进入经验库及 PPO。 [经验库逐状态 CSV](BANK_PHYSICAL_STATES.csv) · [首轮完整 BANK](../runs/m2_bank_01/BANK.json)

随后补齐 30–90° 和 90–180° 两档，库累计 **30 个状态，7 成功、21 直接失败、2 未知**。其中可追溯到真实成功父状态的 8 个逆向样本，6 个确认困难、2 个仍可直接抓取。6 个逆向困难分布在糖盒、芥末瓶与异形物。扩展库保留独立记录，前两次 PPO 更新仍使用首轮冻结库。 [补充逆向库](../runs/m2_reverse_levels_01/BANK.json)

## M3 共享连续 PPO 与动态验证

同一套 PointNet 和 actor/critic 参数覆盖 5 个有直接失败证据的物体，不为单件物体训练网络。Teacher 输入为 128 点 CAD 局部几何、物体姿态速度、TCP、关节夹爪及动作历史，辅以真实成功经验的对称性距离。RSL-RL 更新绑定实际执行的 6D tanh-Gaussian 动作，计算 log probability 时使用 tanh 雅可比校正。动作以 DLS IK 控制 SR5；策略循环结束后回撤、稳定、重新观察并执行物理抓取。每个回合仅把真实抓取成功记作成功，距离项不能触发成功。

该轮 2 次 PPO 更新、240 条记录的策略转移，实际触发 43 次抓取候选，10 个困难训练回合中 7 个完成回撤后的重验证且抓取失败，3 个未知。6 个回合观测到接触，没有达到记录的物体运动门槛。两次 PPO 参数 L2 变化为 0.2965 和 0.1932。动态验证新增 7 个物理失败记录和 0 个成功经验，因此没有从动态新增成功扩大课程。首个候选执行时沿用实时物理状态，后续候选从记录并读回校验的终态重放。正式恢复率只接受同一连续轨迹的成功。 [逐次 PPO 更新](PPO_UPDATES.csv) · [完整回合](RECOVERY_EPISODES.csv) · [CUDA 训练断点](../runs/m3_recovery_01/ppo_0002/policy.pt)

从第 2 次更新断点重新加载模型、Adam 状态和随机数状态，实际完成第 3 次更新，累计 360 条策略转移，参数 L2 变化 0.1567。新增的 5 个困难回合为 0 成功、1 失败、4 未知。其中番茄罐发生 6.15 cm 位移与 97.27° 旋转，后续未达到可靠的重观察条件。 [续训记录](../runs/m3_resume_01/PPO_LOG.json) · [续训回合](../runs/m3_resume_01/ppo_0003/episode.json)

实际机械臂的接触前跟踪仍是瓶颈。冻结普通困难组的批量规划为合法，部分场景实际执行的 TCP 端点误差仍达 7.65–9.14 cm，导致未开始策略接触或无法完成安全重观测。这些回合保留在分母。几何基线的糖盒真实移动 11.54 cm、旋转 23.01°，回撤后重新抓取三次仍失败。 [端点误差](../runs/m3_recovery_01/geometry/reset_audit.json) · [几何真实轨迹](../runs/m3_recovery_01/geometry/manipulation.npz) · [接触与再抓取失败视频帧](media/M3_CONTACT_SHEET.jpg)

## M4 基线和研究裁决

几何和随机使用同一批 5 个实际失败初态、同一个 24 步预算及后续抓取预算，各有 2/5 回合完成回撤重验证，连续恢复均为 0/5。多视角直接基线与初始 CAD 使用同一冻结六初态和 Top-10 上限，均 2/6 成功。标准 PPO 实际完成 2 次更新、240 条策略转移和 34 次抓取候选，真实连续恢复 0/10，7 次完成重观察并验证失败，3 次未知。标准 PPO 用普通困难初态，不使用经验奖励和逆向采样。两组短训练的物理抓取验证开销有差异。当前未开展正式三种子、独立 seen/unseen 评测、动态与静态经验消融，也没有 SR5 真机数据。 [标准 PPO 原始更新](../runs/m4_ppo_standard_01/PPO_LOG.json) · [方法逐回合 CSV](RECOVERY_EPISODES.csv)

官方 GOMP Franka 权重在本机存在。SR5 的同协议 GOMP 参考场基线记为 NOT_RUN。DAPL 面向杂乱场景的接触动态建模，此单目标任务需要任务/动作接口和公平预算适配，记为 NOT_RUN。论文的优先对照保留标准 PPO、直接多视角、同预算几何及随机操作。 [GOMP 官方代码](https://github.com/Colmar-zlicheng/GOMP) · [DAPL 论文与官方项目](https://pku-epic.github.io/DAPL/)

扩大训练前先冻结一批独立困难初态，逐阶段解决接近跟踪和回撤后观测，确认至少几个物体能从同一连续操作轨迹成功抓取。当前结果支持直接抓取链路和物理标签的可用性。对样本效率、动态经验优势和视觉泛化暂无可用结论。

## 运行命令和入口

在 3090 的 `/data/GOMP_Reproduction/SRNew/RAL_Isaac` 运行。所有新输出放入独立目录，脚本拒绝复用已有输出路径。

```bash
cd /data/GOMP_Reproduction/SRNew/RAL_Isaac
stamp="$(date +%Y%m%d_%H%M%S)"
runs="$PWD/isaac/runs"

./isaac/run_3090.sh pilot --observation cad --out "$runs/m1_cad_$stamp"
./isaac/run_3090.sh pilot --observation rgbd --out "$runs/m1_rgbd_$stamp"
./isaac/run_3090.sh pilot --observation cad --multi-view --out "$runs/m4_direct_multiview_$stamp"

./isaac/run_3090.sh collect --source "$runs/m1_cad_$stamp/direct_000/result.json" \
  --random-rounds 1 --reverse-rounds 1 --out "$runs/m2_bank_$stamp"

./isaac/run_3090.sh recover --bank "$runs/m2_bank_$stamp/BANK.json" \
  --horizon 24 --updates 2 --methods geometry random ppo --out "$runs/m3_recovery_$stamp"

./isaac/run_3090.sh recover --bank "$runs/m2_bank_$stamp/BANK.json" \
  --horizon 24 --updates 2 --methods ppo_standard --out "$runs/m4_ppo_standard_$stamp"

./isaac/run_3090.sh recover --bank "$runs/m2_bank_$stamp/BANK.json" \
  --horizon 24 --updates 3 --methods ppo --resume "$runs/m3_recovery_$stamp/ppo_0002/policy.pt" \
  --out "$runs/m3_resume_$stamp"

python3 isaac/dashboard/serve.py --host 0.0.0.0 --port 8773
```

训练看板同步显示保存的更新、仿真阶段、GPU 利用率、物理结果和代表视频，每 4 秒刷新。用实际 IP 在 Firefox 验证了曲线、回合明细与视频播放。代表视频为观测帧采样合成，验收持时按物理仿真时间计算。H.264 不可解码时，页面使用由同一物理记录转换的 WebM。小型结果、源码和代表视频在本地 Git 分支，`isaac/runs/` 保存体积较大的原始文件。GitHub 连接器返回 `push=false`，HTTPS 命令行推送也因缺少凭据被拒。 [训练看板](http://180.201.19.94:8773/) · [糖盒成功视频](media/M1_CAD_SUGAR_SUCCESS.mp4) · [糖盒同初态失败视频](media/M1_CAD_SUGAR_LIFT_FAILED.mp4) · [双相机异形物成功视频](media/M1_RGBD_IRREGULAR_SUCCESS.mp4)
