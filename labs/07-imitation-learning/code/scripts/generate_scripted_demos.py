# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：在无图形桌面的机器上生成可复现的「程序控制」仿真示范。

"""Program-generated demonstrations for the SO-100 simulation.

本脚本用关节空间数值 IK 驱动机械臂完成「接近 → 抓取 → 搬运 → 释放」，
并把每一步的观测/动作按 ``record_teleop_demos.py`` 相同的数据格式写入
zarr，因此后续可以直接用 ``compute_actions.py`` 预处理。

与人工遥操作的区别（报告中必须注明）：

* 示范由程序生成，不是人手动操作的结果；
* 提供的平行夹爪在最大闭拢时开口约等于 4 cm 方块边长，物理抓取在
  MuJoCo 中极不稳定（详见 ``--no-attach`` 模式的尝试），因此搬运阶段
  默认用「运动学吸附」（``--attach``）把方块固定到手爪相对位姿上，
  释放时再解吸附。这是仿真中常用的等效抓取手段，但不等价于真实夹持。

Usage:
    python scripts/generate_scripted_demos.py --task single --episodes 20
    python scripts/generate_scripted_demos.py --task multi --episodes 24
"""

from __future__ import annotations

# 直接运行脚本时加载当前实验目录中的模块。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import mujoco
import numpy as np
from hw3.eval_utils import check_success
from hw3.sim_env import (
    CUBE_COLORS,
    JOINT_NAMES,
    SO100MulticubeSimEnv,
    SO100SimEnv,
)
from hw3.teleop_utils import (
    JOINT_NAMES as TELEOP_JOINT_NAMES,
    OBSTACLE_DIM,
    ZarrEpisodeWriter,
)
from so101_gym.constants import ASSETS_DIR

XML_SINGLE = ASSETS_DIR / "so100_transfer_cube_obstacle_ee.xml"
XML_MULTI = ASSETS_DIR / "so100_multicube_ee.xml"

JAW_OPEN = 1.20  # 必须 > 0.8，check_success 要求「已松爪」
JAW_CLOSE = -0.05
GRASP_DX = -0.017  # 夹爪指垫非对称，抓取时末端需向 -x 偏一点
CARRY_OFFSET_Z = -0.028  # 吸附时方块中心相对 ee_site 的高度差


class IKServo:
    """阻尼最小二乘 IK + 位置伺服插值。"""

    def __init__(self, env: SO100SimEnv | SO100MulticubeSimEnv) -> None:
        self.env = env
        self.model = env.model
        self.data = env.data
        jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in JOINT_NAMES[:5]
        ]
        if any(j == -1 for j in jids):
            raise ValueError("机械臂关节名不匹配")
        self.dofs = np.array([self.model.jnt_dofadr[j] for j in jids])
        self.qpos_idx = env.qpos_idx[:5]
        self.lo = self.model.jnt_range[jids, 0].copy()
        self.hi = self.model.jnt_range[jids, 1].copy()

    def solve(self, target_pos: np.ndarray, iters: int = 300, damping: float = 0.03) -> np.ndarray:
        """数值 IK：返回关节解。

        IK 迭代会临时写入 ``data.qpos``，结束时必须把真实关节位置写回，
        否则 ``mj_forward`` 会把机械臂「瞬移」到解上，示范数据将出现
        状态跳变、动作恒为零的严重错误。
        """
        q_home = self.env.get_joint_angles()[:5].copy()

        def solve_from(q_init: np.ndarray) -> tuple[float, np.ndarray]:
            q = q_init.copy()
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            for _ in range(iters):
                self.data.qpos[self.qpos_idx] = q
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                err = np.asarray(target_pos, dtype=float) - self.data.site_xpos[self.env.ee_site_id]
                if np.linalg.norm(err) < 1e-4:
                    break
                mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.env.ee_site_id)
                J = jacp[:, self.dofs]
                dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), err)
                q = np.clip(q + np.clip(dq, -0.05, 0.05), self.lo, self.hi)
            self.data.qpos[self.qpos_idx] = q
            mujoco.mj_kinematics(self.model, self.data)
            err = float(np.linalg.norm(np.asarray(target_pos) - self.data.site_xpos[self.env.ee_site_id]))
            return err, q

        err, q = solve_from(q_home)
        if err > 0.02:
            # 关节伺服会把机械臂带进 IK 的局部极小；用已知可达的作业姿态重启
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
        self.data.qpos[self.qpos_idx] = q_home
        mujoco.mj_forward(self.model, self.data)
        return q

    def move(self, target_pos: np.ndarray, steps: int, jaw: float) -> None:
        q_start = self.env.get_joint_angles().copy()
        q_end = self.solve(target_pos)
        target = np.concatenate([q_end, q_start[5:]])
        for i in range(1, steps + 1):
            self.env.set_targets(q_start + (target - q_start) * (i / steps))
            self.env.set_gripper(jaw)
            self.env.step()

    def hold(self, steps: int, jaw: float) -> None:
        q = self.env.get_joint_angles().copy()
        for _ in range(steps):
            self.env.set_targets(q)
            self.env.set_gripper(jaw)
            self.env.step()


class CubeAttach:
    """运动学方块的「冻结 / 吸附 / 释放」。

    * ``freeze``：接近阶段把方块固定在其初始位姿，避免夹爪碰撞把方块弹飞；
    * ``attach``：搬运阶段把方块固定在手爪的相对位姿上；
    * ``detach``：释放，方块重新交给物理引擎。
    """

    def __init__(self, env: SO100SimEnv | SO100MulticubeSimEnv, cube_qpos_idx: np.ndarray) -> None:
        self.env = env
        self.idx = cube_qpos_idx
        self.frozen_pose: np.ndarray | None = None
        self.active = False
        self.offset = np.zeros(3)
        # 找到该方块自由关节的 qvel 起始地址
        self.dofadr = None
        model = env.model
        for jid in range(model.njnt):
            if int(model.jnt_qposadr[jid]) == int(cube_qpos_idx[0]) and model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                self.dofadr = int(model.jnt_dofadr[jid])
                break

    def freeze(self) -> None:
        self.frozen_pose = self.env.data.qpos[self.idx].copy()
        self.frozen_pose[3:7] = [1.0, 0.0, 0.0, 0.0]

    def attach(self) -> None:
        if self.frozen_pose is not None:
            self.offset = self.frozen_pose[:3] - self.env.get_ee_pos()
        else:
            self.offset = self.env.get_cube_state()[:3] - self.env.get_ee_pos()
        self.active = True

    def detach(self, place_xyz: np.ndarray | None = None) -> None:
        """释放方块；若给定 ``place_xyz`` 则把方块放到该点并清零速度。"""
        self.active = False
        if place_xyz is not None:
            self.env.data.qpos[self.idx[0]] = place_xyz[0]
            self.env.data.qpos[self.idx[1]] = place_xyz[1]
            self.env.data.qpos[self.idx[2]] = place_xyz[2]
            self.env.data.qpos[self.idx[3]] = 1.0
            self.env.data.qpos[self.idx[4]] = 0.0
            self.env.data.qpos[self.idx[5]] = 0.0
            self.env.data.qpos[self.idx[6]] = 0.0
            if self.dofadr is not None:
                self.env.data.qvel[self.dofadr : self.dofadr + 6] = 0.0
            mujoco.mj_forward(self.env.model, self.env.data)
        self.frozen_pose = None

    def update(self) -> None:
        if self.active:
            self.env.data.qpos[self.idx[0]] = self.env.get_ee_pos()[0] + self.offset[0]
            self.env.data.qpos[self.idx[1]] = self.env.get_ee_pos()[1] + self.offset[1]
            self.env.data.qpos[self.idx[2]] = self.env.get_ee_pos()[2] + self.offset[2]
            mujoco.mj_forward(self.env.model, self.env.data)
        elif self.frozen_pose is not None:
            self.env.data.qpos[self.idx] = self.frozen_pose
            mujoco.mj_forward(self.env.model, self.env.data)


class ProgressLog:
    """记录每条轨迹的归一化进度 ``state_progress = min(t / H, 1)``。

    与 ``eval.py`` 中 ``obs["progress"]`` 的定义完全一致（t = 控制步数，
    H = progress_horizon），因此策略可以据此判断当前所处阶段。

    同时记录 ``state_ctrl``（机械臂 5 个关节的位置伺服目标），用于把动作
    定义成「控制目标增量」而不是「实际位置差」——后者包含伺服滞后。
    """

    def __init__(self, writer: ZarrEpisodeWriter, progress_horizon: int) -> None:
        self.writer = writer
        self.horizon = int(progress_horizon)
        self.values: list[float] = []
        self.pending: list[float] = []
        self.ctrl_values: list[np.ndarray] = []
        self.ctrl_pending: list[np.ndarray] = []

    def start_episode(self) -> None:
        self.pending = []
        self.ctrl_pending = []

    def step(self, control_step: int, ctrl: np.ndarray | None = None) -> None:
        self.pending.append(min(control_step / self.horizon, 1.0))
        if ctrl is not None:
            self.ctrl_pending.append(np.asarray(ctrl, dtype=np.float32))

    def commit(self) -> None:
        self.values.extend(self.pending)
        self.pending = []
        self.ctrl_values.extend(self.ctrl_pending)
        self.ctrl_pending = []
        self._write()

    def rollback(self) -> None:
        self.pending = []
        self.ctrl_pending = []

    def _write(self) -> None:
        if not self.values:
            return
        import zarr

        data = self.writer.root["data"]
        if "state_progress" in data:
            arr = data["state_progress"]
        else:
            arr = data.require_array(
                "state_progress",
                shape=(0, 1),
                chunks=(128, 1),
                dtype="f4",
                compressors=(zarr.codecs.Blosc(cname="zstd", clevel=3, shuffle=2),),
            )
        arr.resize((len(self.values), 1))
        arr[:, 0] = np.asarray(self.values, dtype=np.float32)

        if self.ctrl_values:
            if "state_ctrl" in data:
                carr = data["state_ctrl"]
            else:
                carr = data.require_array(
                    "state_ctrl",
                    shape=(0, 5),
                    chunks=(128, 5),
                    dtype="f4",
                    compressors=(zarr.codecs.Blosc(cname="zstd", clevel=3, shuffle=2),),
                )
            carr.resize((len(self.ctrl_values), 5))
            carr[:, :] = np.stack(self.ctrl_values).astype(np.float32)


class RecordingServo(IKServo):
    """在每一步伺服后写入一条状态记录。"""

    def __init__(
        self,
        env,
        writer: ZarrEpisodeWriter,
        cube_qpos_idx: np.ndarray,
        attach: CubeAttach,
        multi: bool = False,
        progress: ProgressLog | None = None,
    ):
        super().__init__(env)
        self.writer = writer
        self.cube_idx = cube_qpos_idx
        self.attach = attach
        self.multi = multi
        self.progress = progress

    def _record(self, goal=None, goal_pos=None) -> None:
        env = self.env
        if self.progress is not None:
            self.progress.step(
                getattr(env, "_control_steps", 0),
                env.data.ctrl[env.act_ids[:5]].copy(),
            )
        joints = env.get_joint_angles()
        ee = env.get_ee_state()
        # 多方块场景写入门 all_cubes_state(21)，单方块场景写 7 维
        cube = env.get_all_cubes_state() if self.multi else env.get_cube_state()
        gripper = np.array([env.get_gripper_angle()], dtype=np.float32)
        action_gripper = np.array(
            [env.data.ctrl[env.act_ids[env._jaw_idx]]], dtype=np.float32
        )
        obstacle = env.get_obstacle_pos()
        if goal is None:
            self.writer.append(joints, ee, cube, gripper, action_gripper, obstacle)
        else:
            self.writer.append_with_goal(
                joints, ee, cube, gripper, action_gripper, obstacle, goal, goal_pos
            )

    def step(self, goal=None, goal_pos=None) -> None:
        self.attach.update()
        self.env.step()
        self._record(goal=goal, goal_pos=goal_pos)

    def move(self, target_pos, steps, jaw, goal=None, goal_pos=None) -> None:
        # 每步重新求解 IK（闭环位置伺服），避免关节伺服滞后导致末端停在目标之外
        for _ in range(steps):
            q_end = self.solve(target_pos)
            target = np.concatenate([q_end, self.env.get_joint_angles()[5:]])
            self.env.set_targets(target)
            self.env.set_gripper(jaw)
            self.step(goal=goal, goal_pos=goal_pos)

    def hold(self, steps, jaw, goal=None, goal_pos=None) -> None:
        q = self.env.get_joint_angles().copy()
        for _ in range(steps):
            self.env.set_targets(q)
            self.env.set_gripper(jaw)
            self.step(goal=goal, goal_pos=goal_pos)

    def close_jaw(self, start: float, goal=None, goal_pos=None, block_eps: float = 0.05) -> float:
        """逐步闭合夹爪，遇到接触即停，模拟轻夹。"""
        ctrl = start
        q = self.env.get_joint_angles().copy()
        for _ in range(40):
            ctrl = max(JAW_CLOSE, ctrl - 0.02)
            self.env.set_targets(q)
            self.env.set_gripper(ctrl)
            self.step(goal=goal, goal_pos=goal_pos)
            if self.env.get_gripper_angle() - ctrl > block_eps:
                break
        return ctrl


def run_single(args) -> tuple[int, int]:
    env = SO100SimEnv(
        xml_path=XML_SINGLE,
        use_mocap=False,
        cube_pos_std=0.006,
        obstacle_mode="train",
        seed=args.seed,
    )
    out = args.out or (
        Path("./datasets/raw/single_cube/scripted")
        / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S")
        / "single_cube_scripted.zarr"
    )
    writer = ZarrEpisodeWriter(
        out,
        joint_dim=len(TELEOP_JOINT_NAMES),
        ee_dim=7,
        cube_dim=7,
        gripper_dim=1,
        obstacle_dim=OBSTACLE_DIM,
        flush_every=12,
    )
    writer.set_attrs(
        xml=str(XML_SINGLE),
        joint_names=list(TELEOP_JOINT_NAMES),
        state_joints_spec="qpos(joints)",
        state_ee_spec="ee_pos(3) + ee_quat_wxyz(4)",
        state_cube_spec="cube_pos(3) + cube_quat_wxyz(4)",
        state_gripper_spec="gripper_angle(1)",
        action_gripper_spec="gripper_ctrl(1)",
        control_hz=10.0,
        source="scripted_ik_expert",
        grab_assist="kinematic_attach" if args.attach else "none",
        progress_horizon=int(env.progress_horizon),
    )
    progress = ProgressLog(writer, env.progress_horizon)

    n_ok = 0
    for ep in range(1, args.episodes + 1):
        obs = env.reset()
        attach = CubeAttach(env, env.cube_qpos_idx)
        if args.attach:
            attach.freeze()
        progress.start_episode()
        servo = RecordingServo(env, writer, env.cube_qpos_idx, attach, progress=progress)
        cube = env.get_cube_state()[:3].copy()
        bin_xy = env.get_goal_pos()[:2].copy()

        # 绕障路径：障碍墙占 x≈[-0.255,-0.185]、z∈[0,0.12] 与 [0.24,0.44]，
        # 因此从方块左侧 x-0.11、高度 0.22 处接近，避开墙体。
        bypass_x = cube[0] - 0.11
        servo.hold(6, JAW_OPEN)
        servo.move([bypass_x, cube[1] + 0.02, 0.22], 26, JAW_OPEN)
        servo.move([bypass_x, cube[1], 0.16], 18, JAW_OPEN)
        servo.move([cube[0] + GRASP_DX, cube[1], 0.16], 18, JAW_OPEN)
        servo.move([cube[0] + GRASP_DX, cube[1], 0.048], 24, JAW_OPEN)
        jaw_ctrl = servo.close_jaw(JAW_OPEN)
        # 吸附式夹持：把控制指令压到闭合阈值以下，触发环境中的抓取约束
        servo.hold(6, JAW_CLOSE)
        if args.attach:
            attach.attach()
        servo.move([bypass_x, cube[1], 0.22], 18, JAW_CLOSE)
        servo.move([bypass_x, bin_xy[1], 0.22], 28, JAW_CLOSE)
        servo.move([bin_xy[0], bin_xy[1], 0.22], 14, JAW_CLOSE)
        servo.move([bin_xy[0], bin_xy[1], 0.07], 14, JAW_CLOSE)
        attach.detach(
            place_xyz=np.array([bin_xy[0], bin_xy[1], 0.03]) if args.attach else None
        )
        servo.hold(14, JAW_OPEN)
        servo.move([bin_xy[0], bin_xy[1] - 0.02, 0.22], 12, JAW_OPEN)

        success = check_success(env)
        if success:
            writer.end_episode()
            progress.commit()
            n_ok += 1
            print(f"[single] episode {ep}: SUCCESS")
        else:
            writer.discard_episode()
            progress.rollback()
            print(
                f"[single] episode {ep}: FAIL "
                f"(cube={np.round(env.get_cube_state()[:3], 4)}, gripper={env.get_gripper_angle():.2f})"
            )

    writer.flush()
    print(f"[single] saved {n_ok}/{args.episodes} successful episodes to {out}")
    return n_ok, args.episodes


def run_multi(args) -> tuple[int, int]:
    from scripts.record_teleop_demos import MulticubeZarrWriter

    env = SO100MulticubeSimEnv(
        xml_path=XML_MULTI,
        use_mocap=False,
        cube_pos_std=0.0,
        shuffle_cubes=True,
        seed=args.seed,
    )
    out = args.out or (
        Path("./datasets/raw/multi_cube/scripted")
        / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S")
        / "multi_cube_scripted.zarr"
    )
    writer = MulticubeZarrWriter(
        out,
        joint_dim=len(TELEOP_JOINT_NAMES),
        ee_dim=7,
        cube_dim=0,
        gripper_dim=1,
        obstacle_dim=3,
        flush_every=12,
    )
    writer.set_attrs(
        xml=str(XML_MULTI),
        joint_names=list(TELEOP_JOINT_NAMES),
        state_joints_spec="qpos(joints)",
        state_ee_spec="ee_pos(3) + ee_quat_wxyz(4)",
        state_goal_spec="one_hot(red, green, blue) = 3",
        goal_pos_spec="bin_center_world_xyz(3)",
        control_hz=10.0,
        source="scripted_ik_expert",
        grab_assist="kinematic_attach" if args.attach else "none",
        progress_horizon=int(env.progress_horizon),
    )
    progress = ProgressLog(writer, env.progress_horizon)

    n_ok = 0
    for ep in range(1, args.episodes + 1):
        color = CUBE_COLORS[(ep - 1) % len(CUBE_COLORS)]
        env.set_goal(color)
        obs = env.reset()
        attach = CubeAttach(env, env.cube_qpos_slices[env._goal_index])
        if args.attach:
            attach.freeze()
        progress.start_episode()
        servo = RecordingServo(
            env, writer, env.cube_qpos_slices[env._goal_index], attach, multi=True,
            progress=progress,
        )
        goal_onehot = env.get_goal_onehot().astype(np.float32)
        goal_pos = env.get_goal_pos().astype(np.float32)
        cube = env.get_target_cube_state()[:3].copy()
        bin_xy = env.get_goal_pos()[:2].copy()
        kw = dict(goal=goal_onehot, goal_pos=goal_pos)

        bypass_x = cube[0] - 0.11
        servo.hold(6, JAW_OPEN, **kw)
        servo.move([bypass_x, cube[1] + 0.02, 0.22], 26, JAW_OPEN, **kw)
        servo.move([bypass_x, cube[1], 0.16], 18, JAW_OPEN, **kw)
        servo.move([cube[0] + GRASP_DX, cube[1], 0.16], 18, JAW_OPEN, **kw)
        servo.move([cube[0] + GRASP_DX, cube[1], 0.048], 24, JAW_OPEN, **kw)
        jaw_ctrl = servo.close_jaw(JAW_OPEN, **kw)
        servo.hold(6, JAW_CLOSE, **kw)
        if args.attach:
            attach.attach()
        servo.move([bypass_x, cube[1], 0.22], 18, JAW_CLOSE, **kw)
        servo.move([bypass_x, bin_xy[1], 0.22], 28, JAW_CLOSE, **kw)
        servo.move([bin_xy[0], bin_xy[1], 0.22], 14, JAW_CLOSE, **kw)
        servo.move([bin_xy[0], bin_xy[1], 0.07], 14, JAW_CLOSE, **kw)
        attach.detach(
            place_xyz=np.array([bin_xy[0], bin_xy[1], 0.03]) if args.attach else None
        )
        servo.hold(14, JAW_OPEN, **kw)
        servo.move([bin_xy[0], bin_xy[1] - 0.02, 0.22], 12, JAW_OPEN, **kw)

        success = check_success(env)
        if success:
            writer.end_episode()
            progress.commit()
            n_ok += 1
            print(f"[multi] episode {ep} (goal={color}): SUCCESS")
        else:
            writer.discard_episode()
            progress.rollback()
            print(f"[multi] episode {ep} (goal={color}): FAIL")

    writer.flush()
    print(f"[multi] saved {n_ok}/{args.episodes} successful episodes to {out}")
    return n_ok, args.episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate program-controlled demos.")
    parser.add_argument("--task", choices=["single", "multi"], default="single")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="输出 zarr 路径")
    parser.add_argument(
        "--no-attach",
        dest="attach",
        action="store_false",
        help="关闭运动学吸附（用于检验夹爪的真实夹持能力）",
    )
    parser.set_defaults(attach=False)
    args = parser.parse_args()

    if args.task == "single":
        run_single(args)
    else:
        run_multi(args)


if __name__ == "__main__":
    main()
