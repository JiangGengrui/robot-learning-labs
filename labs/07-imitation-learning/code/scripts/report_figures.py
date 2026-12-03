# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：生成报告所需的训练曲线、示范重建帧与闭环轨迹图。

"""Generate figures for the lab report.

产出（保存到 ``../images``）：
  exp7_curves.png        训练/验证损失曲线（BC / DAgger / 多方块）
  exp7_demo_frames.png   示范轨迹重建（接近 / 抓取 / 搬运 / 释放）
  exp7_rollout.png       闭环末端轨迹对比（BC 与 DAgger）
"""

from __future__ import annotations

# 直接运行脚本时加载当前实验目录中的模块。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
import zarr
from hw3.eval_utils import apply_action, infer_action_chunk, load_checkpoint
from hw3.sim_env import SO100SimEnv
from so101_gym.constants import ASSETS_DIR

XML = ASSETS_DIR / "so100_transfer_cube_obstacle_ee.xml"
RAW = Path("datasets/raw/single_cube/v3/single_cube_scripted.zarr")
OUT = Path("../images")
OUT.mkdir(parents=True, exist_ok=True)


def plot_curves() -> None:
    runs = [
        ("BC (chunk=8)", "checkpoints/single_cube/final/best_model_joints_obstacle.history.json"),
        (
            "BC + DAgger (10 eps)",
            "checkpoints/single_cube/final_dagger/best_model_joints_obstacle_dagger10ep.history.json",
        ),
        ("Multicube multitask", "checkpoints/multi_cube/final/best_model_joints_multitask.history.json"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=140)
    for name, path in runs:
        hist = json.load(open(path, encoding="utf-8"))
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        axes[0].plot(ep, hist["train_loss"], label=f"{name} train")
        axes[0].plot(ep, hist["val_loss"], ls="--", label=f"{name} val")
        axes[1].plot(ep, hist["lr"], label=name)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("MSE (normalized action chunk)")
    axes[0].set_title("Training / validation loss")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("learning rate")
    axes[1].set_title("LR schedule (warmup + cosine)")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "exp7_curves.png")
    plt.close(fig)
    print("saved", OUT / "exp7_curves.png")


def demo_frames() -> None:
    root = zarr.open_group(str(RAW), mode="r")
    joints = np.asarray(root["data"]["state_joints"])
    cube = np.asarray(root["data"]["state_cube"])
    env = SO100SimEnv(xml_path=XML, use_mocap=False, seed=0)
    env.reset()
    picks = [(12, "approach"), (40, "grasp"), (120, "transport"), (185, "release")]
    tiles = []
    for t, label in picks:
        env.data.qpos[env.qpos_idx] = joints[t]
        env.data.qpos[env.cube_qpos_idx] = cube[t]
        mujoco.mj_forward(env.model, env.data)
        img = env.render("angle")
        cv2.putText(img, f"t={t} {label}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(img)
    top = np.concatenate(tiles[:2], axis=1)
    bottom = np.concatenate(tiles[2:], axis=1)
    grid = np.concatenate([top, bottom], axis=0)
    cv2.imwrite(str(OUT / "exp7_demo_frames.png"), grid)
    print("saved", OUT / "exp7_demo_frames.png")


def rollout_plot() -> None:
    device = torch.device("cpu")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=140)
    runs = [
        ("BC", "checkpoints/single_cube/final/best_model_joints_obstacle.pt"),
        ("BC+DAgger", "checkpoints/single_cube/final_dagger/best_model_joints_obstacle_dagger10ep.pt"),
    ]
    for ax, (name, ckpt) in zip(axes, runs):
        model, normalizer, _, state_keys, action_keys = load_checkpoint(ckpt, device)
        model.eval()
        env = SO100SimEnv(xml_path=XML, use_mocap=False, seed=2029)
        obs = env.reset()
        cube0 = env.get_cube_state()[:3].copy()
        bin_xy = env.get_goal_pos()[:2].copy()
        ee_xy, cube_xy = [], []
        for _ in range(220):
            for a in infer_action_chunk(model, normalizer, obs, state_keys, device):
                apply_action(env, a, action_keys)
                obs = env.step()
                ee_xy.append(env.get_ee_pos()[:2].copy())
                cube_xy.append(env.get_cube_state()[:2].copy())
        ee_xy = np.asarray(ee_xy)
        cube_xy = np.asarray(cube_xy)
        ax.plot(ee_xy[:, 0], ee_xy[:, 1], lw=1.2, label="EE")
        ax.plot(cube_xy[:, 0], cube_xy[:, 1], lw=1.2, label="cube")
        ax.scatter([cube0[0]], [cube0[1]], marker="s", c="k", s=30, label="cube start")
        ax.scatter([ee_xy[0, 0]], [ee_xy[0, 1]], marker="o", c="b", s=30, label="EE start")
        ax.add_patch(plt.Rectangle((bin_xy[0] - 0.06, bin_xy[1] - 0.06), 0.12, 0.12, fill=False, ec="g", ls="--"))
        ax.text(bin_xy[0] - 0.05, bin_xy[1] + 0.07, "bin", color="g", fontsize=8)
        ax.set_xlim(-0.45, 0.05)
        ax.set_ylim(0.3, 0.85)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"{name}: closed-loop trajectory (top view)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "exp7_rollout.png")
    plt.close(fig)
    print("saved", OUT / "exp7_rollout.png")


if __name__ == "__main__":
    plot_curves()
    demo_frames()
    rollout_plot()
