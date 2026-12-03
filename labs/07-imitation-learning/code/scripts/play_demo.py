# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：在有图形桌面的机器上回放示范或观看策略闭环运行。

"""GUI 回放窗口：看示范轨迹，或看训练好的策略闭环执行。

两种用法：

    # 回放示范（zarr 原始数据，三相机视图）
    python scripts/play_demo.py --zarr datasets/raw/single_cube/v3/single_cube_scripted.zarr

    # 观看策略闭环（等价于 eval.py 去掉 --headless）
    python scripts/play_demo.py --checkpoint checkpoints/single_cube/final/best_model_joints_obstacle.pt

    # 多方块
    python scripts/play_demo.py --checkpoint checkpoints/multi_cube/final/best_model_joints_multitask.pt --multicube

窗口内按键：空格 暂停/继续，n 下一条轨迹，r 重播，q / Esc 退出。
"""

from __future__ import annotations

# 直接运行脚本时加载当前实验目录中的模块。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
import zarr
from hw3.eval_utils import apply_action, check_success, infer_action_chunk, load_checkpoint
from hw3.sim_env import SO100MulticubeSimEnv, SO100SimEnv
from hw3.teleop_utils import CAMERA_NAMES, compose_camera_views
from so101_gym.constants import ASSETS_DIR

XML_SINGLE = ASSETS_DIR / "so100_transfer_cube_obstacle_ee.xml"
XML_MULTI = ASSETS_DIR / "so100_multicube_ee.xml"
WINDOW = "SO100 Playback"
MAX_FRAMES = 0  # >0 时播放若干帧后自动退出（便于无交互自检）


def make_env(multicube: bool, seed: int):
    cls = SO100MulticubeSimEnv if multicube else SO100SimEnv
    return cls(
        xml_path=XML_MULTI if multicube else XML_SINGLE,
        use_mocap=False,
        seed=seed,
    )


def show(env, ep_label: str, frame_idx: int, total: int, paused: bool, extra: str = "") -> int:
    images = {cam: env.render(cam) for cam in CAMERA_NAMES}
    img = compose_camera_views(images, CAMERA_NAMES)
    flag = "PAUSED" if paused else "playing"
    cv2.putText(
        img,
        f"{ep_label}  t={frame_idx}/{total}  {flag}  {extra}",
        (10, img.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )
    cv2.imshow(WINDOW, img)
    return cv2.waitKey(max(1, int(1000 / 10))) & 0xFF


def load_demo_frames(zarr_path: Path):
    """把原始示范 zarr 读成「关节 + 各方块位姿」的帧列表。"""
    root = zarr.open_group(str(zarr_path), mode="r")
    data = root["data"]
    ep_ends = np.asarray(root["meta"]["episode_ends"])
    joints = np.asarray(data["state_joints"])
    if "state_cube" in data:
        cubes = [np.asarray(data["state_cube"])]
    else:
        cubes = [
            np.asarray(data[k])
            for k in ("pos_cube_red", "pos_cube_green", "pos_cube_blue")
            if k in data
        ]
    starts = np.concatenate(([0], ep_ends[:-1]))
    episodes = []
    for s, e in zip(starts, ep_ends):
        s, e = int(s), int(e)
        episodes.append((joints[s:e], [c[s:e] for c in cubes]))
    return episodes, root.attrs.get("xml", "")


def play_demo(env, zarr_path: Path, episode: int, speed: float) -> None:
    episodes, _ = load_demo_frames(zarr_path)
    if not episodes:
        raise SystemExit("该 zarr 中没有轨迹")
    idx = min(max(episode, 0), len(episodes) - 1)
    paused = False
    played = 0
    while True:
        joints, cubes = episodes[idx]
        for t in range(len(joints)):
            played += 1
            if MAX_FRAMES and played > MAX_FRAMES:
                return
            env.data.qpos[env.qpos_idx] = joints[t]
            if isinstance(env, SO100MulticubeSimEnv):
                for slice_idx, cube in zip(env.cube_qpos_slices, cubes):
                    env.data.qpos[slice_idx] = cube[t]
            else:
                env.data.qpos[env.cube_qpos_idx] = cubes[0][t]
            mujoco.mj_forward(env.model, env.data)

            key = show(env, f"demo ep{idx + 1}/{len(episodes)}", t, len(joints), paused, str(zarr_path.name))
            if key in (27, ord("q")):
                return
            while paused:
                key = show(env, f"demo ep{idx + 1}/{len(episodes)}", t, len(joints), True)
                if key == ord(" "):
                    paused = False
                elif key in (27, ord("q")):
                    return
                elif key == ord("n"):
                    idx = (idx + 1) % len(episodes)
                    paused = False
                    break
            if not paused:
                time.sleep(max(0.0, 0.1 / max(speed, 0.1) - 0.1))
        key = show(env, f"demo ep{idx + 1}/{len(episodes)}", len(joints), len(joints), True, "finished")
        if key in (27, ord("q")):
            return
        if key == ord("n") or key == 13:
            idx = (idx + 1) % len(episodes)


def play_policy(env, checkpoint: Path, seed: int, speed: float) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, normalizer, chunk_size, state_keys, action_keys = load_checkpoint(checkpoint, device)
    model.eval()
    print(f"chunk_size={chunk_size}, state_keys={state_keys}, action_keys={action_keys}")

    obs = env.reset()
    paused = False
    t = 0
    queue: list[np.ndarray] = []
    while True:
        if not queue:
            queue = list(infer_action_chunk(model, normalizer, obs, state_keys, device))
        action = queue.pop(0)
        apply_action(env, action, action_keys)
        obs = env.step()
        t += 1

        key = show(env, "policy", t, env.progress_horizon, paused, f"grip={env.get_gripper_angle():.2f}")
        if key in (27, ord("q")):
            return
        if key == ord(" "):
            paused = not paused
        if key == ord("r"):
            obs = env.reset()
            queue, t = [], 0
        while paused:
            key = show(env, "policy", t, env.progress_horizon, True)
            if key == ord(" "):
                paused = False
            elif key in (27, ord("q")):
                return
            elif key == ord("r"):
                obs = env.reset()
                queue, t, paused = [], 0, False
        time.sleep(max(0.0, 0.1 / max(speed, 0.1) - 0.1))
        if check_success(env):
            print(f"SUCCESS at t={t}")
            for _ in range(10):
                show(env, "policy", t, env.progress_horizon, True, "SUCCESS")
            obs = env.reset()
            queue, t = [], 0
        if MAX_FRAMES and t > MAX_FRAMES:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description="GUI playback for demos / policies.")
    parser.add_argument("--zarr", type=Path, default=None, help="回放原始示范 zarr")
    parser.add_argument("--checkpoint", type=Path, default=None, help="回放策略闭环")
    parser.add_argument("--episode", type=int, default=0, help="从第几条轨迹开始（0 起）")
    parser.add_argument("--multicube", action="store_true", help="多方块场景")
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--speed", type=float, default=1.0, help="回放倍速")
    parser.add_argument("--max-frames", type=int, default=0, help=">0 时播放若干帧后自动退出（自检用）")
    args = parser.parse_args()

    global MAX_FRAMES
    MAX_FRAMES = args.max_frames

    if args.zarr is None and args.checkpoint is None:
        raise SystemExit("请用 --zarr 回放示范，或用 --checkpoint 观看策略闭环")

    multicube = args.multicube or (args.zarr is not None and "multi_cube" in str(args.zarr))
    env = make_env(multicube, args.seed)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        if args.zarr is not None:
            play_demo(env, args.zarr, args.episode, args.speed)
        else:
            play_policy(env, args.checkpoint, args.seed, args.speed)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
