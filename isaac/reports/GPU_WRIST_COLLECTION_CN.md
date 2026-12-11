# SR5 腕部抓取采集与朝向恢复筛选

## 主采集数据量

主采集共记录 12 种物体、72 个场景和 111 次实际候选执行。按场景统计，3 个实抓成功，24 个执行候选后失败，28 个未生成合法候选，17 个未通过初态检查。另有 43 条补采、朝向复验和重录记录，其中包含相同初态。跨位置复验尚未确认能稳定造成失败的朝向。逐场景原始数据保存在 `isaac/runs/m2_gpu_wrist_bank_02/PHYSICAL_STATES.csv`。 [主采集看板](http://127.0.0.1:18773/collection?run=m2_gpu_wrist_bank_02)

## 腕部采集后的固定初态 PPO 试训

此前的 `m3_rotation_expanded_01` 在 CAD 辅助口径完成 8 次更新、3,072 步交互和 96 个回合，连续闭环成功为 0。640 × 480 腕部数据入库后，跨位置朝向裁决曾阻断训练。补开的固定初态试验使用一个已经落稳并实际试抓 8 次全失败的 D 和同物体的两个实抓成功参考朝向。D 复制到 8 个 CUDA 场景，唯一训练初态数仍为 1。训练策略读取仿真状态，末端验证从腕部 RGB-D 运行 GraspNet 后实际执行抓取。

补试完成 2 次真实 PPO 更新和 384 步活动策略交互，更新的参数 L2 变化分别为 0.17670 与 0.09390。训练中没有通过实抓验收的恢复。终端检查在已有失败初态未发生符合原判据的接触改变时省去重复试抓。留出的四个初态在训练前冻结，先用同一 640 × 480 抓取设定完成直接抓基线再做检查点测试。训练配置、断点与真实轨迹位于 `isaac/runs/m3_wrist_local_ppo_02/`。 [PPO 训练看板](http://127.0.0.1:18773/?run=m3_wrist_local_ppo_02)

四个留出初态的直接抓基线为 1 个成功、3 个失败，失败初态分别执行了 10、10 和 4 个合法候选。第 2 次更新的检查点在这三个失败初态上各执行 24 步、回撤、等待落稳和重新观察，再执行 10、10 和 2 个新的合法候选。三组均未通过实抓验收，连续恢复为 0/3。一个回合接触并使物体转动 7.95°，其余两个回合转动不足 0.04°。其中一个后续预抓候选触发禁碰检测。基线和检查点测试的原始结果分别保存于 `isaac/runs/m4_wrist_holdouts_01/direct_000/result.json` 和 `isaac/runs/m4_wrist_checkpoint_test_01/RECOVERY_COMPLETE.json`。 [留出测试看板](http://127.0.0.1:18773/?run=m4_wrist_checkpoint_test_01) · [转动 7.95° 的推操作录像](http://127.0.0.1:18773/video/runs/m4_wrist_checkpoint_test_01/ppo_heldout/slot_01_manipulation.mp4)

从第二次更新的断点续训，恢复策略参数、优化器和随机状态。目标为累计 64 次更新，每次 8 个 CUDA 场景各 24 个策略步，计划累计 12,288 个策略步。实际活动步数记录在 `PPO_LOG.json`。已保存第 3 次更新的检查点，前 3 次累计执行 576 个活动策略步，第 3 次更新没有实抓恢复成功。第 16 次和第 64 次保存后，用原先隔离的三个失败初态重复无学习测试。新增 640 × 480 采样为四种物体各重验一个正参考并测试两个朝向扰动，共 12 个场景。达到至少两个物体各自都有实抓成功参考和经实抓验证的失败初态后，才为 24 环境扩展构建共享训练库。扩展阶段加载策略权重并新建优化器。 [续训看板](http://127.0.0.1:8773/?run=m3_wrist_continue_64_01) · [加采看板](http://127.0.0.1:8773/collection?run=m2_wrist_expand_640_01)

## 直接 IK 抓取测速

用同一冻结初态和候选比较 SR5 的执行速度。直接在关节空间向 IK 终点插值时，两个候选均触发桌面接触，原成功候选还触发手臂与物体接触，因此淘汰。随后采用固定 TCP 目标的笛卡尔直线差分 IK，每段只做终点可达性和桌面余量检查。平移速度上限提高到原来的 1.5 倍，夹持和保持判据沿用物理验收，PhysX 持续记录实际接触。

同组 A 第 2 候选的有效执行时间由 7.2 s 降到 5.3 s，快版保持期间最低抬升 9.66 cm。D 第 6 候选在两个版本中均未通过保持。两槽整批的模拟时间由 7.6 s 降到 6.6 s，不含相机录像和 GraspNet 推理的执行墙钟耗时由 38.96 s 降到 33.62 s。禁止接触均为 0。原始记录见 `isaac/runs/m1_direct_ik_speed_01/` 与 `isaac/runs/m1_direct_ik_speed_02/`。

额外四个冻结对照中，原 2 个成功均成功，原 2 个失败均在预抓阶段停止。快版没有触发原资格检查要求重现的禁碰事件，该检查因此记录为 `FAIL`。快版可通过 CUDA 采集配置中的 `cuda_grasp_execution: endpoint_ik` 显式选择，默认使用已验收的 `guarded`。逐场景结果保存于 `isaac/runs/m0_endpoint_ik_grasp_gate_01/summary.json`。

## 相机和视频分辨率

GOMP Student 官方仿真采用三路 NVDR 相机，每路运行 `img_size=(48, 64)`，按宽 × 高是 64 × 48。源码注释中的原始 D435IF 尺寸为 640 × 480。Student 将虚拟深度转换成点云，配置中 `num_obj_point=512`。 [GOMP 官方配置](https://github.com/Colmar-zlicheng/GOMP/blob/main/lib/tasks/gomp_stu_env_cfg.py#L30-L99)

旧 RAL CUDA 批次的腕部图像是 128 × 96 或 256 × 192，外部图像是 256 × 192。旧视频对外部帧每隔一个像素取样，实际编码尺寸是 128 × 96。新批次默认原生渲染两路 640 × 480，并按 5 帧每秒保存原始分辨率 MP4。`CAMERAS.json` 和看板显示当轮实际设置。可通过实验配置中的 `wrist_resolution` 和 `external_resolution` 显式指定其他尺寸。

腕部 RGB-D 供 GraspNet 推理。外部 RGB 同步保存，外部深度仅在仿真中记录作诊断。真实硬件配置保留腕部 RGB-D 和外部固定 RGB。 [640 × 480 仿真采集](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_640x480_01)

新采集首批的两个场景均保存了原生 640 × 480 两路 RGB 和深度。腕部点云分别观测到 1,961 和 1,469 个前景像素，GraspNet 生成了 4 个和 10 个合法候选。第 1 槽的第 1 候选夹持失败，从同一初态执行第 2 候选成功，保持期间最低抬升 9.48 cm，10 个采样均有双指接触且无外部支撑。MP4 和浏览器 WebM 的解码尺寸均为 640 × 480，帧率为 5。原始相机数据见 `isaac/runs/m2_gpu_wrist_640x480_01/bank_000/observations.npz`。 [新录抓取成功](http://180.201.19.94:8773/video/reports/media/SR5_640X480_WRIST_RANK2_SUCCESS.mp4) · [同初态夹持失败](http://180.201.19.94:8773/video/reports/media/SR5_640X480_WRIST_RANK1_CLOSURE_FAILED.mp4)

后续录制使用 GOMP 场景资产自带的台面和物体材质。下文的对照视频录制于哑光蓝色台面的试验批次。蓝色批次在同一冻结状态下比较换色前后的两路深度，最大差值分别为 0.66 μm（腕部）和 0.72 μm（外部），有限深度像素的掩码一致，腕部前景像素计数仍是 1,961 和 1,469。审计数据和成对原图保存于 `isaac/runs/m0_blue_table_visual_02/`。 [GOMP 风格预览](http://127.0.0.1:18773/report/SR5_GOMP_STYLE_PREVIEW.png) · [蓝色台面抓取对照](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_blue_table_pair_01)

## 640 × 480 抓取成功后的姿态扰动

`gomp_seen_049` 的成功初态 `dbfab3a4…` 进入第二批派生试验。两个状态分别重新落稳、从腕部点云生成候选并试抓。第 0 槽相对初态旋转了 133.44°，执行全部 8 个合法候选后失败，其中 2 次夹持失败、1 次未通过保持。第 1 槽相对初态旋转了 79.29°，第 1 个候选通过验收，收入可抓经验。第 0 槽相对初态的 XY 也变化了 54.21 mm，所以这一轮记录的是两个具体状态的抓取结果。蓝色台面复验在三个固定 XY 上用同一物体的两种朝向重新评估。 [扰动后的批次](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_640x480_01&batch=bank_001) · [第 6 候选未通过保持](http://180.201.19.94:8773/video/runs/m2_gpu_wrist_640x480_01/bank_001/slot_00_rank_06_hold_failed.mp4)

蓝色台面复验的六个场景均通过实抓。三个固定位置各自重现原朝向和改变后的朝向，配对实际 XY 最大差为 0.053 mm。扰动后的朝向在三个位置均由第 1 个候选通过实抓，保持期间最低抬升分别为 10.12、10.14 和 10.25 cm，均有 10 个双指接触且无外部支撑的采样。原位置上的失败仍保留为现场约束案例，这个朝向不作为 PPO 的困难起点。同位置原始裁决见 `isaac/runs/m2_gpu_wrist_blue_table_pair_01/MATCHED_ORIENTATION_XY.json`。 [位置 1](http://180.201.19.94:8773/video/runs/m2_gpu_wrist_blue_table_pair_01/crossed_000/slot_01_rank_01_success.mp4) · [位置 2](http://180.201.19.94:8773/video/runs/m2_gpu_wrist_blue_table_pair_01/crossed_000/slot_03_rank_01_success.mp4) · [位置 3](http://180.201.19.94:8773/video/runs/m2_gpu_wrist_blue_table_pair_01/crossed_000/slot_05_rank_01_success.mp4)

另在蓝色台面上恢复上一轮 A 和 D 的两个原始落稳快照，重新采集腕部 RGB-D、运行 GraspNet 并实抓，保存于 `isaac/runs/m2_gpu_wrist_blue_table_case_01/`。复位物体状态误差为 0。A 在第 2 候选成功，保持期间最低抬升 9.42 cm。D 全部 8 个合法候选失败，阶段计数为预抓失败 3、接近失败 2、夹持失败 2、保持失败 1。两个状态的场景判定与原试验一致。 [A 原姿态成功](http://180.201.19.94:8773/video/reports/media/SR5_BLUE_TABLE_A_GRASP_SUCCESS.mp4) · [D 扰动后保持失败](http://180.201.19.94:8773/video/reports/media/SR5_BLUE_TABLE_D_HOLD_FAILED.mp4) · [全部尝试](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_blue_table_case_01&batch=bank_000)

GOMP 原材质下重新录制了双视角全程。左画面是外部固定相机，右画面是腕部相机，每路保留原生 640 × 480。A 保留两个实际候选，第 2 个通过验收。D 保留放置、物理落稳、重新推理及全部 8 个合法候选的执行过程。D 的落稳状态与原试验快照一致。视频字幕标明候选之间恢复同一落稳初态，原始记录、逐候选视频及复现脚本位于 `isaac/runs/m2_gpu_wrist_full_video_01/`。 [双视角全程](http://127.0.0.1:18773/video/reports/media/SR5_GOMP_GRASP_A_TO_D_FULL.mp4) · [A 成功全程](http://127.0.0.1:18773/video/reports/media/SR5_GOMP_GRASP_SUCCESS_FULL.mp4) · [D 失败全程](http://127.0.0.1:18773/video/reports/media/SR5_GOMP_GRASP_FAILURE_FULL.mp4)

## 已完成的物理验证

在 RTX 3090 的 Isaac Sim 5.0 CUDA PhysX 上，用四个冻结初态和原抓取候选核对执行器。两个已知成功复现成功，两个已知失败复现失败，原不安全对照触发了 CUDA 原生接触检测。该检查验证物理执行与安全读数。数据采集阶段才重新使用腕部 RGB-D 生成 GraspNet 6-DoF 候选。

| 试验 | 已结算场景 | 实际执行候选 | 通过 | 有执行但未通过 | 无合法候选 | 未稳定或未安排 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机与历史朝向提议，24 并行场景，首批 | 24 | 34 | 0 | 9 | 9 | 6 |
| 24 并行场景，第二批 | 24 | 35 | 1 | 8 | 10 | 5 |
| 高分辨率腕部参考姿态复验 | 6 | 4 | 1 | 1 | 3 | 1 |
| 仅扰动已有腕部实抓正例的物体 | 6 | 2 | 1 | 0 | 1 | 4 |
| `gomp_seen_049` 固定朝向网格 | 11 | 21 | 6 | 3 | 2 | 0 |

高分辨率腕部复验使用 256 × 192 的 RGB-D。`gomp_seen_049` 的原姿态第 1 个候选成功，保持期间抬升最低 8.93 cm。扰动后有两个落稳状态。一个没有合法候选。另一个的第 1 候选闭合失败，第 2 候选抓起并保持，最低 8.86 cm。两个成功姿态的对称修正朝向差为 19.16°，各有 10 个双指接触和 10 个无外部支撑保持采样。扰动后的第 2 候选成功验证了新姿态可抓，收入正例经验。 [原姿态成功](http://180.201.19.94:8773/video/reports/media/SR5_WRIST_ORIGINAL_RANK1_SUCCESS.mp4) · [扰动后第 1 候选失败](http://180.201.19.94:8773/video/reports/media/SR5_WRIST_ROTATED_RANK1_CLOSURE_FAILED.mp4) · [同初态第 2 候选成功](http://180.201.19.94:8773/video/reports/media/SR5_WRIST_ROTATED_RANK2_SUCCESS.mp4)

固定网格的第 5 槽距最近实抓成功朝向约 90°，10 个候选在同一落稳初态上全部实际执行且失败，其中 6 次接近未达、1 次夹持失败、3 次未通过抬升保持。其余两种有执行但失败的姿态都只到预抓或接近，因此优先对第 5 槽做同位置复验。 [固定网格原始结果](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_reverse_grid_01&batch=bank_000) · [同位置对照](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_matched_xy_01)

复验中，同一失败朝向已在桌面坐标 `(0.53, -0.075)` m 和 `(0.53, 0.075)` m 两处由第 2 个候选实际抓取成功，保持期间最低抬升分别为 8.57 cm 和 8.08 cm，两个回合的 10 个采样均有双指接触且无外部支撑。对照初态实测朝向漂移均小于 0.04°，XY 的放置误差小于 0.03 mm。这两个成功复验已经否证将该朝向作为稳定困难起点的理由。训练门槛要求在规定位置对照中复现困难，当前暂不启动新腕部 PPO。 [第一个位置成功回放](http://180.201.19.94:8773/video/runs/m2_gpu_wrist_matched_xy_01/crossed_000/slot_03_rank_02_success.mp4) · [第二个位置成功回放](http://180.201.19.94:8773/video/runs/m2_gpu_wrist_matched_xy_01/crossed_000/slot_05_rank_02_success.mp4)

第一个 CUDA 腕部采集任务 `m2_gpu_wrist_bank_01` 查出渲染相机的光学变换滞后，整轮结果标为无效并保留诊断文件。修正后，每次渲染使用实际机械臂关节的标定正运动学更新腕部相机，并在读取深度前核对回读变换。`m2_gpu_wrist_bank_02` 是修正后的独立运行。外部固定 RGB 同步保存，可用于后续视觉策略融合。当轮 GraspNet 推理仅使用腕部 RGB-D。

## 物体和姿态筛选

1. 沿可达桌面随机放置。PhysX 记录桌面支撑，速度连续 0.5 s 低于线速度 0.01 m/s 和角速度 0.10 rad/s 后才推理。
2. 腕部 RGB-D 运行 GraspNet。按固定排序，从通过安全与工作空间筛选的候选中执行最多 10 个。每次尝试使用同一已记录初态。达到至少 8 cm 连续抬升、1 s 双指夹持、无外部支撑，且相对滑移与转动通过判据，才算可抓。
3. 有正例时才从该物体的实抓状态派生新朝向。每次扰动重新落稳、观察、预测和实抓。早期候选失败后出现成功时，保留失败轨迹，最终场景标签为可抓。
4. 没有合法候选、观测不合格、未落稳和恢复失败分开记录。候选已执行但预算内全部失败，只能说明当前执行系统的直接抓取失败。对仅存可抓证据的物体停留在直接抓取路径。物体的未测姿态保持未知。
5. 同位置对照在三个预设桌面点复验同一物体的两种朝向。使用落稳后的实际位置和网格对称等价姿态。XY 必须各自落在目标 15 mm 内，配对 XY 相差最多 15 mm，朝向漂移最多 5°。至少两处都复现 A 可抓、改变朝向后进入夹持阶段且候选全部失败，且可比场景没有改变朝向后直接抓取成功，才把该变化纳入此次朝向恢复训练。5° 仅用于判定朝向分离和复位有效性。
6. PPO 用物体所有实抓成功的朝向作为旋转目标集合。实际推进可在可达区域内带来位置移动。源正例只记录扰动来源。运行时的实抓成功仍需通过同一抬升与保持验收。

## 原始数据与复现

- `isaac/runs/m0_gpu_collection_gate_02/summary.json` 保存四个固定执行器对照、冻结状态复位误差和接触读数。
- `isaac/runs/m2_gpu_wrist_bank_02/` 保存正常 24 并行场景采集，`isaac/runs/m2_gpu_wrist_seed_01/` 保存上表高分辨率复验与派生。`PHYSICAL_STATES.csv`、`BANK.json`、各批 `result.json`、`graspnet_raw.npz`、`observations.npz`、`rank_*.npz` 和视频对应到具体候选。
- `isaac/runs/m2_gpu_wrist_orientation_pipeline_01/seed.json` 保存派生状态的筛选。独立 `gpu-reverse` 在一个已验证可抓物体上运行事前固定的朝向网格。`gpu-pair` 在资格满足后复验位置和朝向。若同位置对照未通过，本轮朝向 PPO 保持关闭。
- `isaac/runs/m3_rotation_expanded_01/RECOVERY_COMPLETE.json` 是先前 CAD 提议口径的小规模 PPO 结果。8 次更新共 96 个回合，2 个终点在恢复快照后抓取通过，0 个连续闭环成功。该结果单独保留，与新的腕部正例分开解释。
- 看板按选中的场景和候选读取压缩轨迹。 [24 并行采集](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_bank_02) · [同初态先失败后成功](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_seed_01&batch=bank_001) · [固定朝向网格](http://180.201.19.94:8773/collection?run=m2_gpu_wrist_reverse_grid_01)

```bash
cd /data/GOMP_Reproduction/SRNew/RAL_Isaac
runs="$PWD/isaac/runs"
settings="$PWD/isaac/config/rotation_expanded_3090.json"
gate="$runs/m0_gpu_collection_gate_02/summary.json"
stamp=$(date +%Y%m%d_%H%M%S)
./isaac/run_3090.sh gpu-reverse --settings "$settings" --qualification "$gate" \
  --source "$runs/m2_gpu_wrist_seed_01/BANK.json" --out "$runs/m2_gpu_wrist_reverse_$stamp"
./isaac/run_3090.sh gpu-pair --settings "$settings" --qualification "$gate" \
  --source "$runs/m2_gpu_wrist_reverse_$stamp/BANK.json" --out "$runs/m2_gpu_wrist_matched_$stamp"
./isaac/run_3090.sh recover --settings "$settings" --physics cuda:0 --qualification "$gate" \
  --bank "$runs/m2_gpu_wrist_matched_$stamp/BANK.json" --paired-only \
  --objective mujoco_orientation --methods ppo --updates 2 --horizon 24 --out "$runs/m3_gpu_online_wrist_$stamp"
```
