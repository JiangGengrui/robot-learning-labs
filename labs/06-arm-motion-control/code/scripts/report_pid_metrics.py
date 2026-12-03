# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 报告数据采集脚本 3：基于 IK + 关节空间五次插值参考轨迹的 PID 力矩跟踪实验
# 采集时间、目标关节角、实际关节角、误差、控制力矩与末端位置，并统计跟踪性能指标。
#
# 运行（在 code/ 目录下）：python scripts/report_pid_metrics.py

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import __init__  # noqa: F401
from __init__ import TORQUE_CTRL_XML_PATH
from exercises.ex1 import build_keypoints, ik_track
from exercises.ex2 import generate_quintic_spline_waypoints, pid_control

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SITE = "ee_site"
HOME = np.array([0.0, -1.57, 1.0, 1.0, 0.0, 0.02239])
PTS_PER_SEGMENT = 20      # 每段的插值点数
HOLD_STEPS = 20           # 每个插值点保持的仿真步数（20 × 2 ms = 40 ms）
NUM_JOINTS = 5            # 统计时忽略夹爪关节
JOINT_MARGIN = 0.02       # 逆解投影时与硬限位保持的安全余量（rad）
IMAGES_DIR = Path(__file__).resolve().parents[2] / "images"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

GAIN_SETS = {
    "默认 Kp=150": dict(Kp=150.0, Ki=0.0, Kd=0.01),
    "Kp=50": dict(Kp=50.0, Ki=0.0, Kd=0.01),
    "Kp=400": dict(Kp=400.0, Ki=0.0, Kd=0.01),
    "Kp=150,Ki=30(限幅20)": dict(Kp=150.0, Ki=30.0, Kd=0.01, integral_limit=20.0),
    "Kp=150,Kd=0.15": dict(Kp=150.0, Ki=0.0, Kd=0.15),
}


def ee_position(model, data):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    return data.site(SITE).xpos.copy()


def limit_violation(model, q):
    """单个构型的关节限位越界量（rad），逐关节取正部后返回最大值。"""
    lo, hi = model.jnt_range[:, 0], model.jnt_range[:, 1]
    return float(np.max(np.maximum(lo - q, 0.0) + np.maximum(q - hi, 0.0)))


def ik_track_limited(model, data, target, damping=0.05, pos_gain=1.0, dt=0.05,
                     max_iters=3000, tol=1e-4, margin=JOINT_MARGIN):
    """带关节限位投影的阻尼最小二乘逆解（ex1.ik_track 的可行域增强版）。

    与 ik_track 的唯一区别是每次迭代后把 qpos 投影回 [lo+margin, hi-margin]：
    位置逆解对 5 自由度机械臂是冗余的，不加约束时求解器会收敛到关节越界的
    “翻肘”构型；投影把迭代限制在关节可行域内，得到可直接用于控制的参考角。
    """
    lo = model.jnt_range[:, 0] + margin
    hi = model.jnt_range[:, 1] - margin
    q = np.clip(data.qpos.copy(), lo, hi)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    target = np.asarray(target, dtype=np.float64).ravel()
    err = np.zeros(3)
    it = 0
    for it in range(max_iters):
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err = target - data.site(SITE).xpos
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, model.site(SITE).id)
        J = jacp
        qdot = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), pos_gain * err)
        qdot = np.clip(qdot, -3.0, 3.0)
        q = np.clip(q + qdot * dt, lo, hi)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    return q, float(np.linalg.norm(target - data.site(SITE).xpos)), it + 1


def solve_keypoints(model, data, keypoints):
    """沿轨迹顺序求解关键点逆解：分别用无约束 IK 与限位投影 IK。"""
    # 无约束：ex1.ik_track（用于说明限位越界现象）
    q_free, res_free, viol_free = [], [], []
    q = HOME.copy()
    for target in keypoints:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        q = ik_track(model, data, SITE, target)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        q_free.append(q.copy())
        res_free.append(float(np.linalg.norm(target - data.site(SITE).xpos)))
        viol_free.append(limit_violation(model, q))

    # 限位投影：作为跟踪实验的参考轨迹
    q_lim, res_lim, viol_lim, iters = [], [], [], []
    q = HOME.copy()
    for target in keypoints:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        q, res, it = ik_track_limited(model, data, target)
        q_lim.append(q.copy())
        res_lim.append(res)
        viol_lim.append(limit_violation(model, q))
        iters.append(it)

    return (np.array(q_free), np.array(res_free), np.array(viol_free),
            np.array(q_lim), np.array(res_lim), np.array(viol_lim), np.array(iters))


def build_reference(model, data, keypoints, key_q):
    """关节空间五次插值，并给出“末端空间五次插值 + 逐点限位投影 IK”的对照轨迹。"""
    n = len(keypoints)

    # 1) 关节空间五次插值（首尾闭合，共 n 段）
    joint_refs = []
    for k in range(n):
        joint_refs.append(generate_quintic_spline_waypoints(
            key_q[k], key_q[(k + 1) % n], PTS_PER_SEGMENT))
    joint_refs = np.vstack(joint_refs)

    # 2) 对照：末端空间五次插值后逐点 IK（会出现关节空间跳变）
    ee_refs = []
    for k in range(n):
        ee_refs.append(generate_quintic_spline_waypoints(
            keypoints[k], keypoints[(k + 1) % n], PTS_PER_SEGMENT))
    ee_refs = np.vstack(ee_refs)
    ee_ik_q = []
    q_guess = key_q[0]
    for target in ee_refs:
        data.qpos[:] = q_guess
        mujoco.mj_forward(model, data)
        q, _, _ = ik_track_limited(model, data, target)
        ee_ik_q.append(q.copy())
        q_guess = q
    ee_ik_q = np.array(ee_ik_q)

    return joint_refs, ee_refs, ee_ik_q


def simulate(model, data, refs, ee_refs, gains, label):
    """按参考轨迹做力矩 PID 跟踪，返回逐控制步的时间序列与性能指标。"""
    dt = model.opt.timestep
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    data.qpos[:] = refs[0]
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    history = [np.zeros(model.nv) for _ in range(10)]   # 与原脚本一致的 10 步误差历史
    log = dict(t=[], q_ref=[], q=[], err=[], ctrl=[], ee=[], ee_ref=[])
    unstable = False

    for k, q_ref in enumerate(refs):
        for _ in range(HOLD_STEPS):
            err = q_ref - data.qpos
            history.pop(0)
            history.append(err.copy())
            u = np.clip(pid_control(np.array(history), dt, **gains), lo, hi)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)

            log["t"].append(data.time)
            log["q_ref"].append(q_ref)
            log["q"].append(data.qpos.copy())
            log["err"].append((q_ref - data.qpos).copy())
            log["ctrl"].append(u.copy())
            log["ee"].append(ee_position(model, data))
            log["ee_ref"].append(ee_refs[k])
            if not np.all(np.isfinite(data.qpos)) or np.max(np.abs(data.qpos)) > 20.0:
                unstable = True
                break
        if unstable:
            print(f"  [{label}] 在 t={data.time:.2f} s 发散，终止本组实验")
            break

    series = {key: np.array(val) for key, val in log.items()}
    metrics = compute_metrics(series, lo, hi, unstable)
    return series, metrics


def estimate_lag(ref, act, max_delay=80):
    """用互相关估计实际轨迹相对参考轨迹的滞后步数（1 步 = 2 ms）。"""
    ref = ref - ref.mean()
    act = act - act.mean()
    if np.std(ref) < 1e-9:
        return 0.0
    best, best_delay = -np.inf, 0
    for d in range(max_delay):
        a = ref[: len(ref) - d]
        b = act[d:]
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        if c > best:
            best, best_delay = c, d
    return best_delay * 2.0


def compute_metrics(series, lo, hi, unstable):
    err = series["err"][:, :NUM_JOINTS]
    q = series["q"][:, :NUM_JOINTS]
    q_ref = series["q_ref"][:, :NUM_JOINTS]
    ctrl = series["ctrl"][:, :NUM_JOINTS]

    lags = [estimate_lag(q_ref[:, j], q[:, j]) for j in range(NUM_JOINTS)]
    chatter = np.sqrt(np.mean(np.diff(ctrl, axis=0) ** 2, axis=0))
    ee_err = np.linalg.norm(series["ee"] - series["ee_ref"], axis=1)
    sat = np.mean(np.abs(ctrl) >= 0.999 * np.max(np.abs(hi)))

    return dict(
        steps=int(len(err)),
        duration_s=float(series["t"][-1] if len(err) else 0.0),
        rms_err=float(np.sqrt(np.mean(err ** 2))),
        rms_err_deg=float(np.degrees(np.sqrt(np.mean(err ** 2)))),
        max_err=float(np.max(np.abs(err))),
        final_err=float(np.mean(np.abs(err[-1]))),
        lag_ms=float(np.mean(lags)),
        lag_ms_per_joint=[float(v) for v in lags],
        ctrl_chatter=float(np.mean(chatter)),
        saturation_pct=float(sat * 100.0),
        ee_rms_error=float(np.sqrt(np.mean(ee_err ** 2))),
        ee_rms_error_mm=float(np.sqrt(np.mean(ee_err ** 2)) * 1000),
        ee_max_error_mm=float(np.max(ee_err) * 1000),
        unstable=unstable,
    )


def render_snapshot(model, data, qpos, ee_target, path):
    data.qpos[:] = qpos
    data.mocap_pos[0] = ee_target
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.15, 0.0, 0.2]
    cam.distance = 0.9
    cam.azimuth = 130.0
    cam.elevation = -18.0
    renderer.update_scene(data, camera=cam)
    image = renderer.render()
    renderer.close()
    plt.figure(figsize=(6.4, 4.8))
    plt.imshow(image)
    plt.axis("off")
    plt.tight_layout(pad=0.1)
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="PID 力矩跟踪实验数据采集")
    parser.add_argument("--width", type=float, default=0.25, help="双纽线幅值 a（m）")
    parser.add_argument("--x-offset", type=float, default=0.30, help="轨迹平面到基座的 x 距离（m）")
    parser.add_argument("--z-offset", type=float, default=0.25, help="轨迹平面高度（m）")
    parser.add_argument("--count", type=int, default=16, help="关键点数量")
    args = parser.parse_args()

    IMAGES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(TORQUE_CTRL_XML_PATH))
    data = mujoco.MjData(model)
    print(f"力矩控制模型：nq={model.nq}, nv={model.nv}, dt={model.opt.timestep}, "
          f"ctrlrange=[{model.actuator_ctrlrange[0, 0]:.1f}, {model.actuator_ctrlrange[0, 1]:.1f}]")

    keypoints = build_keypoints(count=args.count, width=args.width,
                                x_offset=args.x_offset, z_offset=args.z_offset)
    (key_q_free, key_res_free, key_viol_free,
     key_q_lim, key_res_lim, key_viol_lim, key_iters) = solve_keypoints(model, data, keypoints)
    key_q, key_res = key_q_lim, key_res_lim

    print(f"关键点 IK（无约束）：残差 均值 {key_res_free.mean() * 1000:.2f} mm，"
          f"最大 {key_res_free.max() * 1000:.2f} mm，"
          f"限位越界最大 {key_viol_free.max():.3f} rad，"
          f"越界点数 {int((key_viol_free > 1e-6).sum())}/{len(keypoints)}")
    print(f"关键点 IK（限位投影）：残差 均值 {key_res_lim.mean() * 1000:.2f} mm，"
          f"最大 {key_res_lim.max() * 1000:.2f} mm，"
          f"限位越界最大 {key_viol_lim.max():.3f} rad，"
          f"平均迭代 {key_iters.mean():.0f} 次")

    with open(RESULTS_DIR / "ik_limited.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "tx", "ty", "tz",
                         "res_free_m", "viol_free_rad", "res_lim_m", "viol_lim_rad", "iters_lim"])
        for i in range(len(keypoints)):
            writer.writerow([i, *[round(v, 6) for v in keypoints[i]],
                             round(float(key_res_free[i]), 8), round(float(key_viol_free[i]), 6),
                             round(float(key_res_lim[i]), 8), round(float(key_viol_lim[i]), 6),
                             int(key_iters[i])])

    joint_refs, ee_path, ee_ik_q = build_reference(model, data, keypoints, key_q_lim)

    # 参考轨迹的连续性：关节空间插值 vs 末端插值后逐点 IK
    dq_joint = np.abs(np.diff(joint_refs, axis=0)).max()
    dq_ee_ik = np.abs(np.diff(ee_ik_q, axis=0)).max()
    print(f"相邻参考点的最大关节增量：关节空间插值 {dq_joint:.4f} rad，"
          f"末端插值+逐点 IK {dq_ee_ik:.4f} rad")

    # 关节空间插值的末端路径与理想 8 字路径的偏差
    path_dev = []
    for q, target in zip(joint_refs, ee_path):
        data.qpos[:] = q
        path_dev.append(float(np.linalg.norm(target - ee_position(model, data))))
    path_dev = np.array(path_dev)
    print(f"关节空间插值的末端路径与理想 8 字的最大偏差 {path_dev.max() * 1000:.2f} mm")

    ee_refs = ee_path

    results, all_series = {}, {}
    for idx, (label, gains) in enumerate(GAIN_SETS.items(), start=1):
        mujoco.mj_resetData(model, data)
        t_start = time.perf_counter()
        series, metrics = simulate(model, data, joint_refs, ee_refs, gains, label)
        metrics["wall_time_s"] = time.perf_counter() - t_start
        results[label] = metrics
        all_series[label] = series
        with open(RESULTS_DIR / f"pid_ts_{idx}.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            header = (["t"] + [f"q_ref{i+1}" for i in range(6)] + [f"q{i+1}" for i in range(6)]
                      + [f"err{i+1}" for i in range(6)] + [f"ctrl{i+1}" for i in range(6)]
                      + ["ee_x", "ee_y", "ee_z", "ee_ref_x", "ee_ref_y", "ee_ref_z"])
            writer.writerow(header)
            for i in range(len(series["t"])):
                writer.writerow([round(series["t"][i], 4)]
                                + [round(v, 6) for v in series["q_ref"][i]]
                                + [round(v, 6) for v in series["q"][i]]
                                + [round(v, 6) for v in series["err"][i]]
                                + [round(v, 4) for v in series["ctrl"][i]]
                                + [round(v, 6) for v in series["ee"][i]]
                                + [round(v, 6) for v in series["ee_ref"][i]])
        m = results[label]
        print(f"{label:22s}: RMS {m['rms_err']:.4f} rad ({m['rms_err_deg']:.2f}°) | "
              f"峰值 {m['max_err']:.4f} rad | 滞后 {m['lag_ms']:.1f} ms | "
              f"力矩抖动 {m['ctrl_chatter']:.2f} | 饱和 {m['saturation_pct']:.1f}% | "
              f"末端 RMS {m['ee_rms_error_mm']:.2f} mm | 发散 {m['unstable']} | "
              f"耗时 {m['wall_time_s']:.2f} s")

    # 控制器单步计算耗时（纯算法部分，不含仿真步进）
    hist = np.zeros((10, model.nv))
    t0 = time.perf_counter()
    for _ in range(20000):
        pid_control(hist, model.opt.timestep, **GAIN_SETS["默认 Kp=150"])
    pid_compute_us = (time.perf_counter() - t0) / 20000 * 1e6
    print(f"PID 单步计算耗时 {pid_compute_us:.1f} us")

    with open(RESULTS_DIR / "pid_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(dict(metrics=results, gain_sets=GAIN_SETS,
                       trajectory=dict(count=args.count, width=args.width,
                                       x_offset=args.x_offset, z_offset=args.z_offset),
                       pts_per_segment=PTS_PER_SEGMENT, hold_steps=HOLD_STEPS,
                       dt=float(model.opt.timestep),
                       pid_compute_us=float(pid_compute_us),
                       duration_s=float(joint_refs.shape[0] * HOLD_STEPS * model.opt.timestep),
                       ik_free=dict(residual_mean_m=float(key_res_free.mean()),
                                    residual_max_m=float(key_res_free.max()),
                                    violation_max_rad=float(key_viol_free.max()),
                                    violation_points=int((key_viol_free > 1e-6).sum())),
                       ik_limited=dict(residual_mean_m=float(key_res_lim.mean()),
                                       residual_max_m=float(key_res_lim.max()),
                                       violation_max_rad=float(key_viol_lim.max()),
                                       mean_iters=float(key_iters.mean())),
                       ik_residual_mean=float(key_res.mean()),
                       ik_residual_max=float(key_res.max()),
                       max_joint_step_joint_interp=float(dq_joint),
                       max_joint_step_ee_interp=float(dq_ee_ik),
                       path_deviation_mm=float(path_dev.max() * 1000)), fh,
                  ensure_ascii=False, indent=2)

    # ---------- 图 1：主关节的跟踪曲线（三组增益） ----------
    ref_motion = np.ptp(joint_refs[:, :NUM_JOINTS], axis=0)
    joint = int(np.argmax(ref_motion))
    print(f"选取运动幅度最大的关节 {joint + 1}（行程 {np.degrees(ref_motion[joint]):.1f}°）作图")
    show_sets = ["默认 Kp=150", "Kp=50", "Kp=400"]
    fig, axes = plt.subplots(len(show_sets), 1, figsize=(9.0, 6.6), sharex=True)
    for ax, label in zip(axes, show_sets):
        series = all_series[label]
        ax.plot(series["t"], np.degrees(series["q_ref"][:, joint]), "k--", lw=1.0, label="目标")
        ax.plot(series["t"], np.degrees(series["q"][:, joint]), lw=1.3, label="实际")
        ax.set_ylabel("角度 / (°)")
        ax.set_title(f"{label}：关节 {joint + 1} 跟踪", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("时间 / s")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-pid-tracking.png", dpi=200)
    plt.close()

    # ---------- 图 2：跟踪误差与局部放大 ----------
    fig = plt.figure(figsize=(9.6, 5.8))
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2)
    for label in show_sets + ["Kp=150,Kd=0.15"]:
        series = all_series[label]
        ax1.plot(series["t"], np.degrees(series["err"][:, joint]), lw=1.0, label=label)
    ax1.set_ylabel("跟踪误差 / (°)")
    ax1.set_title(f"关节 {joint + 1} 的跟踪误差")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)

    t0, t1 = 2.0, 4.0
    for label in show_sets:
        series = all_series[label]
        m = (series["t"] >= t0) & (series["t"] <= t1)
        ax2.plot(series["t"][m], np.degrees(series["q_ref"][m, joint]), "k--", lw=1.0)
        ax2.plot(series["t"][m], np.degrees(series["q"][m, joint]), lw=1.2, label=label)
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("角度 / (°)")
    ax2.set_title(f"局部放大（{t0:.0f}–{t1:.0f} s）")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-pid-error.png", dpi=200)
    plt.close()

    # ---------- 图 3：控制力矩 ----------
    fig, ax = plt.subplots(figsize=(9.0, 3.4))
    for label in ["默认 Kp=150", "Kp=400", "Kp=150,Kd=0.15"]:
        series = all_series[label]
        ax.plot(series["t"], series["ctrl"][:, joint], lw=1.0, label=label)
    ax.axhline(100.0, color="tab:red", ls="--", lw=0.8)
    ax.axhline(-100.0, color="tab:red", ls="--", lw=0.8, label="控制限幅 ±100")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("力矩指令（× gear 50）")
    ax.set_title(f"关节 {joint + 1} 的控制力矩")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-pid-ctrl.png", dpi=200)
    plt.close()

    # ---------- 图 4：指标对比 ----------
    labels = list(results.keys())
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.0))
    pairs = [("rms_err_deg", "RMS 跟踪误差 / (°)"),
             ("lag_ms", "跟踪滞后 / ms"),
             ("ctrl_chatter", "力矩抖动 RMS"),
             ("saturation_pct", "力矩饱和比例 / %")]
    for ax, (key, ylabel) in zip(axes.ravel(), pairs):
        vals = [results[l][key] for l in labels]
        ax.bar(x, vals, color="tab:blue", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y")
        for xi, v in zip(x, vals):
            ax.text(xi, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-pid-metrics.png", dpi=200)
    plt.close()

    # ---------- 图 5：末端位置误差 ----------
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    for label in labels:
        series = all_series[label]
        ee_err = np.linalg.norm(series["ee"] - series["ee_ref"], axis=1) * 1000
        ax.plot(series["t"], ee_err, lw=1.0, label=label)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("末端位置误差 / mm")
    ax.set_title("PID 跟踪过程中的末端位置误差")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-pid-ee.png", dpi=200)
    plt.close()

    render_snapshot(model, data, joint_refs[len(joint_refs) // 2], ee_refs[len(ee_refs) // 2],
                    IMAGES_DIR / "fig-sim-pid.png")
    print("PID 实验完成，图与数据已写入", IMAGES_DIR, "和", RESULTS_DIR)


if __name__ == "__main__":
    main()
