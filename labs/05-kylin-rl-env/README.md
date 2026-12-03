# 05 · 国产化系统上的强化学习环境

在银河麒麟桌面操作系统 V10 SP1 上，从零搭一套可复现的 Python 3.10 强化学习环境，并用 CartPole 图形演示验证整条链路。

这个实验解决的其实不是"装包"，而是三个具体问题：系统 Python 只有 3.8 且不能换、PyTorch CPU wheel 不在常规 PyPI 镜像里、Isaac Lab 对 glibc 有硬性下限。

<p align="center"><img src="../../docs/images/lab05-cartpole.png" width="52%" alt="CartPole 随机动作演示窗口"></p>

## 环境

| 项目 | 配置 |
|------|------|
| 宿主 | Windows + VMware Workstation，4 vCPU / 8 GB / 60 GB 动态磁盘，NAT 网络 |
| 客户机 | 银河麒麟桌面操作系统 V10 SP1（x86_64），glibc 2.31 |
| Python | 3.10.x（Miniconda 环境 `rl-course`） |
| 核心包 | torch 2.9.0+cpu、torchvision 0.24.0+cpu、gymnasium[classic-control]、stable-baselines3[extra] |

完整的环境搭建步骤、镜像配置与故障表见 [docs/environment.md](../../docs/environment.md)。

## 验证

```bash
conda activate rl-course
python verify_env.py
```

脚本依次打印各包版本、CUDA 是否可用、张量运算结果，然后用随机动作跑 `CartPole-v1` 200 步（带窗口渲染），最后输出"最小环境验证通过！"。

实测：

| 项目 | 结果 |
|------|------|
| PyTorch | 2.9.0+cpu，`torch.cuda.is_available()` 为 False（CPU 版预期） |
| 张量运算 | `[1.0, 2.0] * 2 → [2.0, 4.0]` |
| 依赖一致性 | `pip check` 无冲突 |
| CartPole | 窗口正常弹出、可交互、正常退出 |

> 随机动作演示只验证环境接口与渲染，**不代表模型已训练**；真正训练要用 `PPO(...).learn()`。

## 扩展组件的实测结论

| 组件 | 结果 |
|------|------|
| Atari（ALE） | `gymnasium[atari]` 可装，`ALE/Breakout-v5` 空间正常，窗口可运行 |
| Isaac Lab 3.0 | **装不上**：`omniverseclient==2.74.0` 只发 manylinux_2_35 轮子，本机 glibc 2.31；强装后报 `GLIBC_2.32 not found` |

Isaac Lab 的失败是系统级硬约束，不是操作问题：官方要求 Ubuntu 22.04+（glibc ≥ 2.35）与 NVIDIA 驱动，麒麟 V10 SP1 与无独显的机器都无法满足。

## 结构

| 文件 | 职责 |
|------|------|
| `verify_env.py` | 版本打印 + 张量自检 + CartPole 200 步交互 |

## 已知问题

- 别动系统 Python：升级 3.8 会连带破坏 `apt`。
- conda 25.x 会检查 Anaconda 官方仓库条款，报 `CondaToSNonInteractiveError` 时换国内镜像源即可绕过。
- 阿里云的 pytorch-wheels 目录必须用 `--find-links`，且版本号带 `+cpu`，否则报"没有任何版本"。
- 代理只在确有需要时配置，收尾要清掉；否则梯子一关，所有包管理命令都会超时，症状极像"网络又坏了"。
