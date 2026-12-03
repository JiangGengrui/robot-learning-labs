# 环境搭建

四个实验对环境的依赖分成两套：实验 5 要在**国产化系统**里造一个干净的 Python 3.10 环境（目的是验证"国产系统也能跑现代 RL 栈"），实验 6~8 在任何有 Python 3.10 的机器上都能跑。

## 1. 实验 5：麒麟 V10 SP1

| 项目 | 实测配置 |
|------|----------|
| 系统 | 银河麒麟桌面操作系统 V10 SP1（x86_64） |
| 宿主 | Windows + VMware Workstation，4 vCPU / 8 GB / 60 GB 动态磁盘 |
| 系统 Python | `python3` 为 3.8.10（裸 `python` 甚至指向 2.7.18） |
| glibc | 2.31 |
| 显卡 | 无 NVIDIA 独显（只有核显），因此所有训练都只能走 CPU |

### 1.1 为什么必须用 conda

PyTorch、Gymnasium 要求 Python ≥ 3.10，而系统 3.8 被 `apt` 等组件硬编码依赖，直接升级会连带破坏包管理器；`venv` 只能复用 3.8，造不出 3.10。所以用 conda 提供独立的解释器，不动系统：

```bash
conda create -n rl-course python=3.10 -y
conda activate rl-course
which python && python -V          # 必须指向 ~/miniconda3/envs/rl-course/bin/python
```

### 1.2 镜像与 CPU wheel

```bash
# PyPI 走清华镜像
python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# CPU 版 PyTorch：阿里云的 pytorch-wheels 是"文件目录"而不是 PEP 503 索引
python -m pip install torch==2.9.0+cpu torchvision==0.24.0+cpu \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cpu/ \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 先 torch 再 SB3，顺序不能反
python -m pip install 'gymnasium[classic-control]' 'stable-baselines3[extra]' \
  numpy scipy matplotlib tqdm
```

三个必须同时满足的细节：

1. `--find-links` 而不是 `--index-url`：该地址是文件列表，当索引用会报 `from versions: none`；
2. 版本号要带 `+cpu` 后缀：`==2.9.0` 匹配不到 `2.9.0+cpu`（PEP 440 本地标签）；
3. `--index-url` 仍要指向 PyPI 镜像，供 sympy、networkx、filelock 等依赖下载。

### 1.3 常见故障

| 症状 | 判断 | 处理 |
|------|------|------|
| `apt` 报"无法解析域名" | DNS 未配置，不是网卡问题 | `getent hosts pypi.org` 验证；改 `nmcli` 或 `resolv.conf` |
| `apt` 报"没有可安装候选" | 包名不对（如 `libgl1-mesa-glx` → `libgl1`） | 换包名，不要怀疑网络 |
| `conda create` 报 `CondaToSNonInteractiveError` | 未接受 Anaconda 官方仓库条款（conda 25.x 起检查） | 换国内镜像源，或按提示接受条款 |
| `pip` 报 `HTTP 000` / 反复重试 | 外网受限或代理残留 | 先换镜像；代理只在必要时配，收尾必须清掉 |
| 宿主机开了代理，虚拟机仍连不上 | 系统代理只改应用层，不影响 NAT 转发 | 需 TUN/全局模式，或在虚拟机内显式指定代理 |

### 1.4 Isaac Lab：可以明确地不装

实测结论（麒麟 V10 SP1，2026 年版本线）：

- 官方 3.0 线改用 uv，`uv sync --extra isaacsim` 能完成 439 个包的依赖解析，但卡在 `omniverseclient==2.74.0`：只提供 `manylinux_2_35` 轮子，本机是 `manylinux_2_31`。
- 强行下载该轮子后用 `ctypes` 加载，系统直接报 `version 'GLIBC_2.32' not found`（该库最高要 2.35），libstdc++ 还缺 `GLIBCXX_3.4.30`。
- 系统 libc 最高只提供 GLIBC 2.30，glibc 不能单独升级；再加上没有 NVIDIA GPU（`nvidia-smi` 不存在）。

因此这不是"装法不对"，而是系统与硬件级的硬约束。要跑 Isaac Lab 需要 Ubuntu 22.04+ 与 CUDA 显卡，与实验目标（验证国产系统上的基础 RL 栈）无关，写进报告作为扩展结论即可。

## 2. 实验 6~8：通用 Python 环境

| 实验 | 依赖 | 说明 |
|------|------|------|
| 06 | `gymnasium==1.2.3`、`mujoco==3.5.0`、`stable_baselines3==2.7.1`、`tensorboard`、`matplotlib>=3.9` | SB3 训练 PPO；绘图脚本需要 matplotlib |
| 07 | `torch`、`zarr`、`opencv-python`、`dm-control`、`pyquaternion` | 数据读写与场景工具；`pip install -e .` 可把 `so101_gym`、`hw3` 装成包 |
| 08 | `torch`、`gymnasium`、`mujoco`、`tqdm`、`moviepy`、`pygame` | 自己实现算法，不依赖 SB3 |

```bash
cd labs/06-arm-motion-control/code && pip install -r requirements.txt
cd labs/07-imitation-learning/code && pip install -r requirements.txt
cd labs/08-robot-rl/code && pip install -r requirements.txt
```

### 2.1 图形与无图形

- MuJoCo 3.5 的 `mujoco.viewer` 需要图形会话；服务器上用 `--headless`，离屏渲染走 `MUJOCO_GL=egl` 或 `osmesa`。
- macOS 上直接 `python scripts/xxx.py` 打开窗口会失败，改用环境里的 `mjpython`。
- 训练脚本默认不开窗口（`train.py` 的 `--render` 才显示），避免在无桌面机器上卡住。

### 2.2 版本坑

- **numpy 2.x 需要 matplotlib ≥ 3.9**，否则报告绘图脚本会因 ABI 不匹配报错。
- **SB3 与 torch 有下限约束**（2.9 版要求 torch ≥ 2.8），安装顺序必须是 torch → gymnasium → sb3。
- **`meshdir` 是相对 XML 所在目录解析的**：传相对路径给 `MjModel.from_xml_path` 会在中文路径或换工作目录时找不到 STL，代码里统一先 `Path(...).resolve()`。
- **torch 别混装 CUDA 版**：CPU 机器上装 CUDA wheel 会多下约 2 GB 且完全用不上。
