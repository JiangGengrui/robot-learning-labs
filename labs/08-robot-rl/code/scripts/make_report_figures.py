# 微处理器与机器人 · 实验8：机器人强化学习
# 从训练日志生成报告用的学习曲线。

import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT_DIR / "logs" / "run"
IMAGE_DIR = ROOT_DIR.parent / "images"


def plot_dqn():
    log_path = RUN_DIR / "dqn_train.log"
    if not log_path.exists():
        return
    episodes, returns = [], []
    pattern = re.compile(r"Episode (\d+), Average Return: ([0-9.]+)")
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = pattern.search(line)
        if match:
            episodes.append(int(match.group(1)))
            returns.append(float(match.group(2)))

    plt.figure(figsize=(7, 3.2))
    plt.plot(episodes, returns, color="#1f77b4", marker="o", markersize=2.5)
    plt.xlabel("Training episodes")
    plt.ylabel("Mean return (last 10 episodes)")
    plt.ylim(0, 520)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "exp8_dqn_curve.png", dpi=200)
    plt.close()


def parse_ppo(path):
    pattern = re.compile(
        r"iteration=(\d+)/\d+ step=(\d+) .*?"
        r"mean_ee_tracking_error=([0-9.]+) .*?eval_return=([0-9.\-]+)"
    )
    data = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = pattern.search(line)
        if match:
            data.append(
                (
                    int(match.group(2)),
                    float(match.group(3)),
                    float(match.group(4)),
                )
            )
    return np.array(data)


def parse_sac(path):
    pattern = re.compile(
        r"step=(\d+) ee_tracking_error=([0-9.]+) .*?eval_return=([0-9.\-]+)"
    )
    data = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = pattern.search(line)
        if match:
            data.append(
                (
                    int(match.group(1)),
                    float(match.group(2)),
                    float(match.group(3)),
                )
            )
    return np.array(data)


def curve_stats(arrays, max_step):
    grid = np.linspace(0, max_step, 101)
    error_curves, return_curves = [], []
    for array in arrays:
        array = array[array[:, 0] <= max_step]
        if len(array) < 2:
            continue
        order = np.argsort(array[:, 0])
        array = array[order]
        error_curves.append(np.interp(grid, array[:, 0], array[:, 1]))
        return_curves.append(np.interp(grid, array[:, 0], array[:, 2]))
    return (
        grid,
        np.mean(error_curves, axis=0),
        np.std(error_curves, axis=0),
        np.mean(return_curves, axis=0),
        np.std(return_curves, axis=0),
    )


def plot_rl_curves():
    ppo = [
        parse_ppo(path)
        for path in (RUN_DIR / f"ppo_seed{seed}.log" for seed in (42, 43, 44))
        if path.exists()
    ]
    sac = [
        parse_sac(path)
        for path in (RUN_DIR / f"sac_seed{seed}.log" for seed in (42, 43, 44))
        if path.exists()
    ]
    ppo = [array for array in ppo if len(array) > 0]
    sac = [array for array in sac if len(array) > 0]
    if not ppo or not sac:
        return

    max_step = min(
        max(array[:, 0].max() for array in ppo),
        max(array[:, 0].max() for array in sac),
    )
    ppo_stats = curve_stats(ppo, max_step)
    sac_stats = curve_stats(sac, max_step)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, values, label in (
        (axes[0], (ppo_stats[1], ppo_stats[2], sac_stats[1], sac_stats[2]), "Mean end-effector error / m"),
        (axes[1], (ppo_stats[3], ppo_stats[4], sac_stats[3], sac_stats[4]), "Evaluation return"),
    ):
        ppo_mean, ppo_std, sac_mean, sac_std = values
        grid = ppo_stats[0]
        ax.plot(grid, ppo_mean, color="#1f77b4", label="PPO")
        ax.fill_between(grid, ppo_mean - ppo_std, ppo_mean + ppo_std, color="#1f77b4", alpha=0.2)
        ax.plot(grid, sac_mean, color="#d62728", label="SAC")
        ax.fill_between(grid, sac_mean - sac_std, sac_mean + sac_std, color="#d62728", alpha=0.2)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "exp8_rl_curves.png", dpi=200)
    plt.close()



def plot_diagnostics():
    import json

    diag_dir = ROOT_DIR / "logs" / "diagnose"
    files = {
        "PPO": diag_dir / "ppo_seed44.json",
        "SAC": diag_dir / "sac_seed42.json",
    }
    if not all(path.exists() for path in files.values()):
        return

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    colors = {"PPO": "#1f77b4", "SAC": "#d62728"}
    for label, path in files.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        mean = np.array(data["error_curve_mean"])
        std = np.array(data["error_curve_std"])
        steps = np.arange(1, len(mean) + 1)
        axes[0].plot(steps, mean, color=colors[label], label=label)
        axes[0].fill_between(steps, mean - std, mean + std, color=colors[label], alpha=0.2)

    axes[0].set_xlabel("Control step within episode")
    axes[0].set_ylabel("Mean end-effector error / m")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    for label, pattern in (("PPO", "ppo_seed*.json"), ("SAC", "sac_seed*.json")):
        xs, ys = [], []
        for path in sorted(diag_dir.glob(pattern)):
            data = json.loads(path.read_text(encoding="utf-8"))
            xs.extend(e["target_distance"] for e in data["episodes"])
            ys.extend(e["mean_error"] for e in data["episodes"])
        axes[1].scatter(xs, ys, s=10, alpha=0.6, color=colors[label], label=label)

    axes[1].set_xlabel("Target distance from base / m")
    axes[1].set_ylabel("Episode mean error / m")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "exp8_diagnose.png", dpi=200)
    plt.close()

if __name__ == "__main__":
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    plot_dqn()
    plot_rl_curves()
    plot_diagnostics()
    print("figures written to", IMAGE_DIR)
