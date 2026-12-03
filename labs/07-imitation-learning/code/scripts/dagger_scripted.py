# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：在无图形环境下用脚本专家做数据聚合，补充策略访问到的状态。

"""Simulated (scripted-expert) DAgger data collection.

流程（与手册 3.4 一致）：

1. 运行当前策略闭环执行，得到策略自己访问到的状态；
2. 在每个访问到的状态上，用脚本专家（数值 IK + 分阶段航点）重新求出
   **专家动作标签**；
3. 只保存「策略状态 + 专家动作」样本，写成与 ``compute_actions.py``
   输出同构的 processed zarr，供 ``train.py --extra-zarr`` 使用。

注意：这里的专家是**程序**而不是真人接管，接管界面也没有被使用。报告中
必须如实说明这一点，不能称为人工接管结果。

Usage:
    python scripts/dagger_scripted.py \
        --checkpoint checkpoints/single_cube/prog8/best_model_joints_obstacle.pt \
        --num-episodes 10 --seed 3001 \
        --output datasets/processed/single_cube/dagger_scripted.zarr
"""

from __future__ import annotations

# 直接运行脚本时加载当前实验目录中的模块。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
import zarr
from hw3.eval_utils import apply_action, check_success, infer_action_chunk, load_checkpoint
from hw3.sim_env import JOINT_NAMES, SO100SimEnv
from so101_gym.constants import ASSETS_DIR

XML_PATH = ASSETS_DIR / "so100_transfer_cube_obstacle_ee.xml"
GRASP_DX = -0.017
JAW_OPEN = 1.20
JAW_CLOSE = -0.05


class ScriptedExpert:
    """分阶段航点 + 数值 IK 的脚本专家（与示范生成脚本同一套运动学）。

    每个阶段给出一个末端目标点，专家动作为「朝该目标走一小步」的关节增量；
    末端到达当前目标后自动进入下一阶段，因此对任意访问状态都能给出标签。
    """

    def __init__(self, env: SO100SimEnv) -> None:
        self.env = env
        model = env.model
        jids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES[:5]
        ]
        self.dofs = np.array([model.jnt_dofadr[j] for j in jids])
        self.qidx = env.qpos_idx[:5]
        self.lo = model.jnt_range[jids, 0].copy()
        self.hi = model.jnt_range[jids, 1].copy()

    def solve(self, target_pos: np.ndarray, iters: int = 200) -> np.ndarray:
        model, data = self.env.model, self.env.data
        q_home = self.env.get_joint_angles()[:5].copy()

        def solve_from(q_init: np.ndarray) -> tuple[float, np.ndarray]:
            q = q_init.copy()
            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))
            for _ in range(iters):
                data.qpos[self.qidx] = q
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                err = np.asarray(target_pos, dtype=float) - data.site_xpos[self.env.ee_site_id]
                if np.linalg.norm(err) < 1e-4:
                    break
                mujoco.mj_jacSite(model, data, jacp, jacr, self.env.ee_site_id)
                J = jacp[:, self.dofs]
                dq = J.T @ np.linalg.solve(J @ J.T + 0.03**2 * np.eye(3), err)
                q = np.clip(q + np.clip(dq, -0.05, 0.05), self.lo, self.hi)
            data.qpos[self.qidx] = q
            mujoco.mj_kinematics(model, data)
            err = float(np.linalg.norm(np.asarray(target_pos) - data.site_xpos[self.env.ee_site_id]))
            return err, q

        err, q = solve_from(q_home)
        if err > 0.02:
            for seed in (
                np.array([-0.51, -1.29, 1.72, 1.22, 0.0]),
                np.array([-0.48, -1.11, 1.67, 1.05, 0.0]),
                np.array([0.0, -1.57, 1.57, 1.57, 0.0]),
            ):
                err2, q2 = solve_from(seed)
                if err2 < err:
                    err, q = err2, q2
                if err < 1e-3:
                    break
        # IK 迭代临时改写了 qpos，必须恢复真实状态
        data.qpos[self.qidx] = q_home
        mujoco.mj_forward(model, data)
        return q

    def build_plan(self, cube: np.ndarray, bin_xy: np.ndarray) -> list[dict]:
        bypass_x = cube[0] - 0.11
        return [
            dict(target=np.array([bypass_x, cube[1] + 0.02, 0.22]), jaw=JAW_OPEN, tol=0.02),
            dict(target=np.array([bypass_x, cube[1], 0.16]), jaw=JAW_OPEN, tol=0.02),
            dict(target=np.array([cube[0] + GRASP_DX, cube[1], 0.16]), jaw=JAW_OPEN, tol=0.02),
            dict(target=np.array([cube[0] + GRASP_DX, cube[1], 0.048]), jaw=JAW_OPEN, tol=0.02),
            dict(target=None, jaw=JAW_CLOSE, hold=6),  # 闭合夹爪，触发吸附
            dict(target=np.array([bypass_x, cube[1], 0.22]), jaw=JAW_CLOSE, tol=0.02),
            dict(target=np.array([bypass_x, bin_xy[1], 0.22]), jaw=JAW_CLOSE, tol=0.02),
            dict(target=np.array([bin_xy[0], bin_xy[1], 0.22]), jaw=JAW_CLOSE, tol=0.02),
            dict(target=np.array([bin_xy[0], bin_xy[1], 0.07]), jaw=JAW_CLOSE, tol=0.02),
            dict(target=None, jaw=JAW_OPEN, hold=6),  # 松开
            dict(
                target=np.array([bin_xy[0], bin_xy[1] - 0.02, 0.22]),
                jaw=JAW_OPEN,
                tol=0.02,
            ),
        ]

    def act(self, plan: list[dict], phase: int, hold_left: int) -> tuple[np.ndarray, float, int, int]:
        """返回 (关节增量动作, 夹爪 ctrl, 新阶段, hold_left)。"""
        seg = plan[min(phase, len(plan) - 1)]
        q_now = self.env.get_joint_angles()[:5].copy()
        ee = self.env.get_ee_pos()

        if seg["target"] is None:
            # 夹爪动作阶段：保持位置，夹爪按固定步长运动
            hold_left -= 1
            action = np.zeros(5, dtype=np.float32)
            if hold_left <= 0:
                phase += 1
                hold_left = 12
            return action, seg["jaw"], phase, hold_left

        err = seg["target"] - ee
        if np.linalg.norm(err) < seg["tol"] and phase < len(plan) - 1:
            phase += 1
            seg = plan[phase]
            if seg["target"] is None:
                return np.zeros(5, dtype=np.float32), seg["jaw"], phase, 12
            err = seg["target"] - ee

        q_target = self.solve(seg["target"])
        action = np.clip((q_target - q_now) * 0.6, -0.12, 0.12).astype(np.float32)
        return action, seg["jaw"], phase, hold_left


def main() -> None:
    parser = argparse.ArgumentParser(description="Scripted-expert DAgger collection.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=140)
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/processed/single_cube/dagger_scripted.zarr"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, normalizer, chunk_size, state_keys, action_keys = load_checkpoint(
        args.checkpoint, device
    )
    model.eval()

    env = SO100SimEnv(xml_path=XML_PATH, use_mocap=False, seed=args.seed)
    expert = ScriptedExpert(env)
    horizon = int(env.progress_horizon)

    states_j, states_g, states_c, states_p = [], [], [], []
    acts_j, acts_g = [], []
    ep_ends: list[int] = []
    n_labeled = 0
    n_success = 0

    for ep in range(1, args.num_episodes + 1):
        obs = env.reset()
        cube = env.get_cube_state()[:3].copy()
        bin_xy = env.get_goal_pos()[:2].copy()
        plan = expert.build_plan(cube, bin_xy)
        phase, hold_left = 0, 12
        queue: list[np.ndarray] = []
        ep_len = 0

        while ep_len < args.max_steps and phase < len(plan) - 1:
            if not queue:
                queue = list(
                    infer_action_chunk(model, normalizer, obs, state_keys, device)
                )
            policy_action = queue.pop(0)
            expert_j, expert_grip, phase, hold_left = expert.act(plan, phase, hold_left)

            # 记录「策略访问到的状态 + 专家动作标签」
            state_j = env.get_joint_angles()[:5].astype(np.float32)
            state_g = np.array([env.get_gripper_angle()], dtype=np.float32)
            state_c = env.get_cube_state().astype(np.float32)
            progress = np.array([min(ep_len / horizon, 1.0)], dtype=np.float32)
            states_j.append(state_j)
            states_g.append(state_g)
            states_c.append(state_c)
            states_p.append(progress)
            acts_j.append(expert_j)
            acts_g.append(np.array([expert_grip], dtype=np.float32))
            n_labeled += 1

            apply_action(env, policy_action, action_keys)  # 策略自己走
            obs = env.step()
            ep_len += 1

        if check_success(env):
            n_success += 1
        ep_ends.append(len(states_j))
        print(f"[dagger] episode {ep}: {ep_len} steps, phase={phase}, success={check_success(env)}")

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(out), mode="w", zarr_format=3)
    data = root.require_group("data")
    meta = root.require_group("meta")
    comp = (zarr.codecs.Blosc(cname="zstd", clevel=3, shuffle=2),)
    data.create_array("state_joints", data=np.stack(states_j), compressors=comp)
    data.create_array("state_gripper", data=np.stack(states_g), compressors=comp)
    data.create_array("state_cube", data=np.stack(states_c), compressors=comp)
    data.create_array("state_progress", data=np.stack(states_p), compressors=comp)
    data.create_array("action_joints", data=np.stack(acts_j), compressors=comp)
    data.create_array("action_gripper", data=np.stack(acts_g), compressors=comp)
    meta.create_array("episode_ends", data=np.asarray(ep_ends, dtype=np.int64), compressors=comp)
    root.attrs["progress_horizon"] = horizon
    root.attrs["num_dagger_episodes"] = args.num_episodes
    root.attrs["num_episodes"] = args.num_episodes
    root.attrs["num_transitions"] = n_labeled
    root.attrs["expert"] = "scripted_ik_expert (程序专家，非人工接管)"
    print(
        f"[dagger] saved {n_labeled} expert-labelled steps / {args.num_episodes} episodes "
        f"(policy successes {n_success}/{args.num_episodes}) -> {out}"
    )


if __name__ == "__main__":
    main()
