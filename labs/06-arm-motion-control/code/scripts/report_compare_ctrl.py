# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 报告数据采集脚本 6：在同一批固定目标、同一初始关节构型下对比
#   (a) IK + PID 力矩控制（500 Hz 内环，10 Hz 采样统计）
#   (b) PPO 位置控制策略（10 Hz 决策）
# 记录：每回合平均/最终末端误差、成功率、控制器单步计算耗时。
#
# 运行（在 code/ 目录下）：
#   python scripts/report_compare_ctrl.py --model logs/so100_tracking/so100_tracking_x/model_400 --targets 10

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import __init__  # noqa: E402,F401
from __init__ import TORQUE_CTRL_XML_PATH  # noqa: E402
from env.so100_tracking_env import SO100TrackEnv  # noqa: E402
from exercises.ex2 import generate_quintic_spline_waypoints, pid_control  # noqa: E402
from report_pid_metrics import HOME, ik_track_limited  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

IMAGES_DIR = ROOT.parent / "images"
RESULTS_DIR = ROOT.parent / "results"
XML = ROOT / "so101_gym" / "assets" / "so100_pos_ctrl.xml"

GAINS = dict(Kp=150.0, Ki=0.0, Kd=0.01, integral_limit=20.0)
RAMP_STEPS = 250          # 目标关节角在 0.5 s 内五次平滑过渡，避免阶跃冲击
THRESHOLD = 0.03
HIST = 10


def sample_targets(n, seed):
    """按环境 reset_target_position 的采样范围生成固定目标（相对基座偏移）。"""
    rng = np.random.default_rng(seed)
    low = np.array([0.2, -0.2, 0.1])
    high = np.array([0.4, 0.2, 0.4])
    offs = low + (high - low) * rng.random((n, 3))
    return offs


def sample_q0(seed):
    rng = np.random.default_rng(seed)
    return HOME + rng.uniform(-0.5, 0.5, size=HOME.shape)


def run_pid(model, data, q0, q_goal, n_ctrl_steps):
    """500 Hz 力矩 PID 跟踪，按 10 Hz 采样记录末端误差。"""
    dt = model.opt.timestep
    ramp = generate_quintic_spline_waypoints(q0, q_goal, RAMP_STEPS + 1)[1:]
    ref = np.vstack([ramp, np.repeat(q_goal[None, :], n_ctrl_steps * 50 - RAMP_STEPS, axis=0)])

    data.qpos[:] = q0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    hist = np.zeros((HIST, model.nv))
    errs, ee_hist, ctrl_hist = [], [], []
    t_ctrl = 0.0
    for k in range(ref.shape[0]):
        err = ref[k] - data.qpos
        hist = np.roll(hist, -1, axis=0)
        hist[-1] = err
        t0 = time.perf_counter()
        u = pid_control(hist, dt, **GAINS)
        t_ctrl += time.perf_counter() - t0
        data.ctrl[:] = np.clip(u, -100.0, 100.0)
        mujoco.mj_step(model, data)
        if (k + 1) % 50 == 0:
            ee = float(np.linalg.norm(data.site("ee_site").xpos - data.mocap_pos[0]))
            errs.append(ee)
            ee_hist.append(ee)
            ctrl_hist.append(u.copy())
    return dict(errs=np.array(errs), ee_hist=np.array(ee_hist),
                ctrl=np.array(ctrl_hist), compute_us=t_ctrl / ref.shape[0] * 1e6,
                joint_err=float(np.mean(np.abs(ref[-1] - data.qpos))))


def run_constant(env, q0, target, n_ctrl_steps):
    """基线：始终输出动作 0（等价于把 6 个关节推向各自行程中点），衡量“不做策略”的水平。"""
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[:] = q0
    env.data.mocap_pos[0] = target
    mujoco.mj_forward(env.model, env.data)
    env.current_step = 0
    errs = []
    for _ in range(n_ctrl_steps):
        _, _, term, trunc, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        errs.append(float(info["ee_tracking_error"]))
        if term or trunc:
            break
    return dict(errs=np.array(errs))


def run_ppo(model_ppo, env, q0, target, n_ctrl_steps):
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[:] = q0
    env.data.mocap_pos[0] = target
    mujoco.mj_forward(env.model, env.data)
    env.current_step = 0
    obs = env._get_obs()
    errs, t_ctrl = [], 0.0
    for _ in range(n_ctrl_steps):
        t0 = time.perf_counter()
        action, _ = model_ppo.predict(obs, deterministic=True)
        t_ctrl += time.perf_counter() - t0
        obs, _, term, trunc, info = env.step(action)
        errs.append(float(info["ee_tracking_error"]))
        if term or trunc:
            break
    return dict(errs=np.array(errs), compute_us=t_ctrl / len(errs) * 1e6)


def main():
    p = argparse.ArgumentParser(description="PID 与 PPO 同条件对比")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--targets", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()

    IMAGES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    tmodel = mujoco.MjModel.from_xml_path(str(TORQUE_CTRL_XML_PATH))
    tdata = mujoco.MjData(tmodel)
    env = SO100TrackEnv(XML, render_mode=None)
    n_ctrl = env.max_episode_length
    model_ppo = PPO.load(str(a.model), device="cpu")
    base = env.data.body("Base").xpos.copy()

    offs = sample_targets(a.targets, a.seed)
    rows, curves = [], []
    for i in range(a.targets):
        target = base + offs[i]
        q0 = sample_q0(a.seed + 100 + i)

        # --- 初始末端-目标距离与目标关节角 ---
        tdata.qpos[:] = q0
        mujoco.mj_forward(tmodel, tdata)
        init_dist = float(np.linalg.norm(tdata.site("ee_site").xpos - target))
        tdata.qpos[:] = np.clip(q0, tmodel.jnt_range[:, 0] + 0.02, tmodel.jnt_range[:, 1] - 0.02)
        mujoco.mj_forward(tmodel, tdata)
        q_goal, res, _ = ik_track_limited(tmodel, tdata, target)

        tdata.mocap_pos[0] = target
        pid = run_pid(tmodel, tdata, q0, q_goal, n_ctrl)
        ppo = run_ppo(model_ppo, env, q0, target, n_ctrl)
        base_line = run_constant(env, q0, target, n_ctrl)

        rows.append(dict(
            index=i + 1,
            target_x=float(target[0]), target_y=float(target[1]), target_z=float(target[2]),
            init_dist_mm=float(init_dist * 1000),
            q0=" ".join(f"{v:.4f}" for v in q0),
            ik_residual_mm=float(res * 1000),
            pid_mean_mm=float(pid["errs"].mean() * 1000),
            pid_final_mm=float(pid["errs"][-1] * 1000),
            pid_success=int(pid["errs"][-1] <= THRESHOLD),
            pid_compute_us=float(pid["compute_us"]),
            pid_joint_err_deg=float(np.degrees(pid["joint_err"])),
            ppo_mean_mm=float(ppo["errs"].mean() * 1000),
            ppo_final_mm=float(ppo["errs"][-1] * 1000),
            ppo_success=int(ppo["errs"][-1] <= THRESHOLD),
            ppo_compute_us=float(ppo["compute_us"]),
            base_mean_mm=float(base_line["errs"].mean() * 1000),
            base_final_mm=float(base_line["errs"][-1] * 1000),
            base_success=int(base_line["errs"][-1] <= THRESHOLD),
        ))
        curves.append((pid["errs"], ppo["errs"]))
        print(f"目标 {i + 1:2d}: 初始 {init_dist * 1000:5.1f} mm | IK {res * 1000:5.2f} mm | "
              f"PID 平均 {rows[-1]['pid_mean_mm']:7.1f} 最终 {rows[-1]['pid_final_mm']:7.1f} | "
              f"PPO 平均 {rows[-1]['ppo_mean_mm']:7.1f} 最终 {rows[-1]['ppo_final_mm']:7.1f} | "
              f"常值基线 {rows[-1]['base_final_mm']:7.1f}")

    env.close()

    pid_mean = np.array([r["pid_mean_mm"] for r in rows])
    ppo_mean = np.array([r["ppo_mean_mm"] for r in rows])
    pid_fin = np.array([r["pid_final_mm"] for r in rows])
    ppo_fin = np.array([r["ppo_final_mm"] for r in rows])
    base_fin = np.array([r["base_final_mm"] for r in rows])
    summary = dict(
        model=str(a.model), targets=a.targets, seed=a.seed, threshold_m=THRESHOLD,
        ctrl_steps=n_ctrl, duration_s=float(n_ctrl * env.ctrl_timestep),
        pid=dict(gains=GAINS, mean_err_mm=float(pid_mean.mean()),
                 median_err_mm=float(np.median(pid_mean)),
                 final_err_mean_mm=float(pid_fin.mean()),
                 final_err_median_mm=float(np.median(pid_fin)),
                 success_rate=float(np.mean([r["pid_success"] for r in rows])),
                 compute_us=float(np.mean([r["pid_compute_us"] for r in rows]))),
        ppo=dict(mean_err_mm=float(ppo_mean.mean()),
                 median_err_mm=float(np.median(ppo_mean)),
                 final_err_mean_mm=float(ppo_fin.mean()),
                 final_err_median_mm=float(np.median(ppo_fin)),
                 success_rate=float(np.mean([r["ppo_success"] for r in rows])),
                 compute_us=float(np.mean([r["ppo_compute_us"] for r in rows]))),
        baseline=dict(mean_err_mm=float(np.mean([r["base_mean_mm"] for r in rows])),
                      final_err_mean_mm=float(base_fin.mean()),
                      success_rate=float(np.mean([r["base_success"] for r in rows]))))
    print("\n== 汇总 ==")
    for tag in ("pid", "ppo"):
        s = summary[tag]
        print(f"{tag.upper()}: 平均误差 {s['mean_err_mm']:.1f} mm，最终误差均值 "
              f"{s['final_err_mean_mm']:.1f} mm（中位数 {s['final_err_median_mm']:.1f} mm），"
              f"成功率 {s['success_rate']:.0%}，单步计算 {s['compute_us']:.1f} us")
    b = summary["baseline"]
    print(f"常值基线: 平均误差 {b['mean_err_mm']:.1f} mm，最终误差均值 "
          f"{b['final_err_mean_mm']:.1f} mm，成功率 {b['success_rate']:.0%}")

    with open(RESULTS_DIR / "compare_ctrl.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS_DIR / "compare_ctrl.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # ---------- 图：逐目标对比 + 典型回合误差曲线 ----------
    fig = plt.figure(figsize=(9.2, 6.4))
    ax1 = fig.add_subplot(2, 1, 1)
    x = np.arange(1, a.targets + 1)
    base_mean = np.array([r["base_mean_mm"] for r in rows])
    ax1.bar(x - 0.26, pid_mean, width=0.25, color="tab:blue", alpha=0.85, label="IK + PID（力矩，500 Hz）")
    ax1.bar(x, ppo_mean, width=0.25, color="tab:green", alpha=0.85, label="PPO（位置，10 Hz）")
    ax1.bar(x + 0.26, base_mean, width=0.25, color="tab:gray", alpha=0.7, label="常值动作基线")
    ax1.axhline(THRESHOLD * 1000, color="tab:red", ls="--", lw=0.9, label="成功门限 30 mm")
    ax1.set_ylabel("回合平均末端误差 / mm")
    ax1.set_xlabel("固定测试目标")
    ax1.set_xticks(x)
    ax1.set_yscale("log")
    ax1.grid(alpha=0.3, which="both", axis="y")
    ax1.legend(fontsize=8, ncol=3)
    ax1.set_title("相同初始构型与相同目标下的两种控制方法对比", fontsize=10)

    ax2 = fig.add_subplot(2, 1, 2)
    k = int(np.argsort(pid_mean)[len(pid_mean) // 2])
    ax2.plot((np.arange(len(curves[k][0])) + 1) * env.ctrl_timestep,
             curves[k][0] * 1000, "o-", ms=3, lw=1.1, color="tab:blue", label="IK + PID")
    ax2.plot((np.arange(len(curves[k][1])) + 1) * env.ctrl_timestep,
             curves[k][1] * 1000, "s-", ms=3, lw=1.1, color="tab:green", label="PPO")
    ax2.axhline(THRESHOLD * 1000, color="tab:red", ls="--", lw=0.9)
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("末端距离误差 / mm")
    ax2.set_yscale("log")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=8)
    ax2.set_title(f"目标 {k + 1} 的误差收敛过程（每回合 10 s，100 个控制步）", fontsize=10)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-ctrl-compare.png", dpi=200)
    plt.close()
    print("图与数据已写入", IMAGES_DIR, "和", RESULTS_DIR)


if __name__ == "__main__":
    main()
