# Robot Learning Labs

**四个跑在 CPU 上的机器人学习实验。** 从国产化操作系统上搭仿真环境开始，依次做机械臂运动规划与控制、模仿学习、强化学习；全部在 MuJoCo 仿真里完成，不需要 GPU，也不依赖真机。

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.5-1a4b8c?style=flat-square)](https://mujoco.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%20CPU-EE4C2C?style=flat-square)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

<p align="center">
  <img src="docs/images/lab06-sim-pid.png" width="30%" alt="MuJoCo 中执行的 PID 跟踪">
  <img src="docs/images/lab07-demo_frames.png" width="34%" alt="示范数据的四个时刻">
  <img src="docs/images/lab08-policy_slip02.png" width="27%" alt="滑移 0.2 时的贪心策略">
</p>
<p align="center"><sub>左：力矩 PID 跟踪"8"字参考　中：示范重放的接近/抓取/搬运/放置　右：滑移 0.2 下学到的最优绕行策略</sub></p>

## 亮点

| | |
|---|---|
| **4 个实验、约 1.25 万行 Python** | 环境搭建、运动规划与控制、模仿学习、强化学习，每份代码独立可跑 |
| **同一条机器人链路** | 三个实验共用 SO-100/SO-101 五轴臂的 MuJoCo 模型，观测、动作、奖励、评估口径统一 |
| **解析法 vs 学习法有对照** | 同一 10 个目标上，PID 定点误差 0.5 mm／PPO 17.9 mm，单步耗时 9.0 µs／169.5 µs，差距用数据说清 |
| **失败也量化** | 模仿学习闭环成功率 0% 被拆成"执行误差 10 cm"与"夹爪夹持上限"两层，并测到 4 cm 方块在 4.2 cm 开口里抬升 3 cm 滑脱 |
| **指标口径齐全** | 每个数字都标注阈值、种子、回合数；DP 两种实现互校，PPO/SAC 用同一测试种子与同一目标集 |
| **可复现** | 训练、评估、绘图全部脚本化，报告里的数字都能追到 `results/` 下的 CSV/JSON |

## 实验

| 实验 | 内容 | 关键技术 | 规模（行） |
|------|------|----------|:----------:|
| [`labs/05-kylin-rl-env`](labs/05-kylin-rl-env/) | 国产化系统上的 Python 强化学习环境 | conda 隔离、PyTorch CPU wheel、Gymnasium、Stable-Baselines3、镜像与代理 | 29 |
| [`labs/06-arm-motion-control`](labs/06-arm-motion-control/) | 机械臂逆解、五次插值、力矩 PID 与 PPO 跟踪 | 阻尼最小二乘 + 限位投影、五次时间缩放、MuJoCo 力矩控制、SB3 PPO | 2.6k |
| [`labs/07-imitation-learning`](labs/07-imitation-learning/) | 从示范学习抓取，含 DAgger 与目标条件策略 | 动作块行为克隆、FiLM 目标条件、zarr 数据集、闭环评估 | 5.9k |
| [`labs/08-robot-rl`](labs/08-robot-rl/) | 动态规划 → DQN → PPO/SAC 的递进训练 | 策略/价值迭代、DQN 目标网络与回放、PPO 裁剪、SAC 双 Q 与温度自适应 | 4.0k |

四份实验按"先看清环境，再控制、再模仿、最后自学"的顺序递进，后三个共用同一个 SO-100 场景与同一套评估协议。

## 架构

```mermaid
flowchart TB
    subgraph ENV["环境层"]
        E1["麒麟 V10 SP1<br/>conda + Python 3.10"]
        E2["MuJoCo 3.5<br/>SO-100 五轴臂"]
        E3["zarr 示范数据<br/>/ 内置网格世界"]
    end

    subgraph ALG["算法层"]
        A1["逆解 DLS + 限位投影"]
        A2["五次插值 + 力矩 PID"]
        A3["行为克隆 + DAgger"]
        A4["DP / DQN / PPO / SAC"]
    end

    subgraph EVAL["评估层"]
        V1["无窗口 30 回合<br/>固定种子"]
        V2["误差 / 成功率 / 耗时<br/>CSV + JSON"]
    end

    E1 --> E2
    E2 --> A2
    E2 --> A1
    E3 --> A3
    E2 --> A3
    E2 --> A4
    A1 --> A2
    A2 --> V1
    A3 --> V1
    A4 --> V1
    V1 --> V2
```

分层、各实验的观测/动作/奖励定义与评估协议见 [docs/architecture.md](docs/architecture.md)，环境搭建与踩坑见 [docs/environment.md](docs/environment.md)。

## 环境要求

| 组件 | 版本 | 说明 |
|------|------|------|
| Python | 3.10 | 实验 5 用 conda 隔离；实验 6~8 要求 ≥3.8/3.10 |
| MuJoCo | 3.5.0 | 纯 CPU 渲染即可，无显卡也能跑 |
| PyTorch | 2.9.0+cpu | CPU wheel 需用 `--find-links` 装（见环境文档） |
| Gymnasium / SB3 | 1.2.3 / 2.7.1 | 实验 6 训练 PPO |
| zarr / dm-control | 随实验 7 依赖 | 读写示范数据集 |

## 快速开始

```bash
# 实验 5：环境自检（在虚拟机的 conda 环境里执行）
cd labs/05-kylin-rl-env && python verify_env.py

# 实验 6：逆解 → 插值 → PID，再训练/评估 PPO
cd labs/06-arm-motion-control/code
pip install -r requirements.txt
python scripts/inverse_kinematics.py
python scripts/pid_control.py
python scripts/train.py --num_envs 1 --max_iterations 50
python scripts/eval_headless.py --model models/model_400.zip --episodes 30 --seed 9001

# 实验 7：生成示范 → 训练 → 闭环评估
cd labs/07-imitation-learning/code
pip install -r requirements.txt
python scripts/generate_scripted_demos.py --task single --episodes 20
python scripts/train.py --epochs 120
python scripts/eval.py --checkpoint <模型.pt> --headless --num-episodes 30 --seed 2029

# 实验 8：DP / DQN / PPO / SAC
cd labs/08-robot-rl/code
pip install -r requirements.txt
python scripts/run_policy_iteration.py
python scripts/run_value_iteration.py
python scripts/train_dqn.py
python scripts/train_ppo.py --seed 42
python scripts/train_sac.py --seed 42
```

实验 6 的图形窗口在 macOS 上要用 `mjpython` 启动；其余脚本支持 `--headless`，服务器上可直接跑。

## 仓库结构

```
.
├── labs/
│   ├── 05-kylin-rl-env/          # 环境搭建与自检脚本
│   ├── 06-arm-motion-control/    # 逆解 / 插值 / PID / PPO
│   │   ├── code/                 #   env + exercises + scripts + MuJoCo 资产
│   │   ├── models/               #   已训练的 PPO 检查点
│   │   └── results/              #   IK / 插值 / PID / 对比的 CSV 与 JSON
│   ├── 07-imitation-learning/    # 行为克隆 / DAgger / 目标条件
│   │   └── code/                 #   hw3 策略与数据管线 + scripts + 场景
│   └── 08-robot-rl/              # DP / DQN / PPO / SAC
│       ├── code/                 #   envs + rl 算法 + exercises + scripts
│       └── results/              #   逐回合诊断 JSON、价值与策略图
└── docs/
    ├── architecture.md           # 分层、观测/动作/奖励、评估协议
    ├── environment.md            # 麒麟环境、镜像、CPU wheel、Isaac Lab 结论
    └── images/
```

示范数据集（约 39 MB）与训练检查点（约 12 MB）未入库：前者可用 `generate_scripted_demos.py` 重新生成，后者由训练脚本产出。

## 设计要点

1. **每个结论都要有对照量。** 逆解的解析导数对数值差分、PID 对常值动作基线、PPO 对 PID，比较才有意义；单独一条误差曲线说明不了"好不好"。
2. **数值细节决定结果对不对。** `meshdir` 相对路径必须转绝对路径、`mj_jacSite` 的 `point` 参数决定雅可比相对末端还是世界原点、显式积分步长决定 `Kp=400` 会不会出现极限环——这些都不写在算法公式里。
3. **离线损失不能预测闭环成功率。** 实验 7 中验证损失从 0.622 降到 0.195，闭环成功率始终是 0；决定成败的是执行误差累积与夹爪几何。
4. **报告数字必须带口径。** 残差要连同阈值一起报（1 mm 阈值下 0.99 mm，阈值放到 10 mm 就只有 9.94 mm），成功率要连同门限一起报（2 cm 与 5 cm 差别是 2/90 对 48/90）。
5. **失败要定位到层。** 是"没学会"还是"动作范围不够"还是"物理上做不到"，用动作饱和率、误差曲线、几何测量逐层排除，而不是笼统归因于训练不足。

## 实测数据

| 实验 | 指标 | 结果 |
|------|------|------|
| 05 | 环境链路 | Python 3.10 隔离环境，torch 2.9.0+cpu，CartPole 200 步可交互；Atari 可装可用；Isaac Lab 因 glibc 2.31 < 2.35 无法安装 |
| 06 | 逆解精度 | 16 个关键点残差均值 1.14 mm、最大 2.82 mm；限位投影后 0.0996 mm 且 0 越界 |
| 06 | 五次插值 | 端点位置/速度/加速度严格为 0，速度与解析导数最大偏差 4.9×10⁻⁴ |
| 06 | PID 跟踪 | 关节 RMS 0.34°、末端 RMS 3.13 mm、滞后 2.8 ms（Kp=150） |
| 06 | 控制对比 | PID 定点 0.5 mm / 100% / 9.0 µs；PPO 17.9 mm / 90% / 169.5 µs；常值基线 135.4 mm / 0% |
| 07 | 行为克隆 | 验证损失 0.195~0.622，闭环成功率 0/30、0/60；根因是执行误差 + 夹爪 4.2 cm 开口夹 4 cm 方块 |
| 08 | 动态规划 | 策略迭代与价值迭代起点价值差 ≤2×10⁻³；滑移 0→0.2 使起点价值从 −7.46 降到 −16.98 |
| 08 | DQN | 最佳检查点 30 回合全部 500 分；最终检查点 449.4 分、成功率 46.7% |
| 08 | PPO vs SAC | 末端误差 5.14±1.08 cm 对 7.06±0.67 cm；2 cm 成功率 2/90 对 0/90；随机策略 28.5 cm |

## 已知限制

- 训练全部在 CPU 上完成，PPO 约 8~11 分钟、SAC 约 15~20 分钟（20 万环境步）；只用了 1 个任务、3 个种子，结论只在该预算下成立。
- 实验 7 的示范由脚本专家生成，**不是人工遥操作**；DAgger 的"接管"同样由脚本专家在策略访问到的状态上重新标注，接口与真实接管一致但不等价。
- 实验 7 的抓取成功率上限为 0：4 cm 方块与夹爪 4.2 cm 有效开口只形成线/棱接触，脚本专家在物理模式下也抓不起来。
- 实验 5 的 Isaac Lab 扩展在麒麟 V10 SP1 上不可行（`omniverseclient` 只提供 manylinux_2_35 轮子），且本机无 NVIDIA GPU，换配置无法绕过。
- MuJoCo 图形窗口在无桌面的服务器上不可用，只能用 `--headless` 与离屏渲染。

## 路线图

- [ ] 把三个实验共用的 SO-100 场景与工具函数抽成公共包，消除模型文件重复
- [ ] 实验 7 补上滚动时域执行（动作块只执行前几步），对比反馈频率对成功率的影响
- [ ] 实验 8 增加 10 个训练种子的置信区间，并固定测试目标列表
- [ ] 为每个实验加一条 CPU 冒烟测试（10 步训练 + 1 回合评估），纳入 CI

## 许可

代码以 [MIT](LICENSE) 发布。SO-101 模型资源来自公开的 SO-ARM100 项目，其许可见 `so101_gym/assets/trs_so_arm100/LICENSE`；MuJoCo 与 Gymnasium 按其各自许可使用。
