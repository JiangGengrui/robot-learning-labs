# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 报告数据采集脚本 1：8 字关键点、阻尼最小二乘逆运动学的误差/迭代/奇异度统计，
# 关节限位影响、工作空间可达性、超范围目标与阻尼系数对比。
#
# 运行（在 code/ 目录下）：python scripts/report_ik_metrics.py

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from __init__ import XML_PATH
from exercises.ex1 import build_keypoints, get_lemniscate_keypoint

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SITE = "ee_site"
JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
IMAGES_DIR = Path(__file__).resolve().parents[2] / "images"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def ee_position(model, data, qpos):
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    return data.site(SITE).xpos.copy()


def singular_metrics(model, data, qpos):
    """位置雅可比（去掉不影响末端位置的夹爪关节）的奇异值，用于衡量奇异程度。"""
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, model.site(SITE).id)
    jac_pos = jacp[:, :5]  # 只保留 5 个运动关节
    s = np.linalg.svd(jac_pos, compute_uv=False)
    cond = s[0] / max(s[-1], 1e-12)
    return jac_pos, s, cond


def joint_violation(model, qpos):
    """返回越界量（rad）与越界最严重的关节名。"""
    lower, upper = model.jnt_range[:, 0], model.jnt_range[:, 1]
    over = np.maximum(qpos - upper, 0.0) + np.maximum(lower - qpos, 0.0)
    worst = int(np.argmax(over))
    return float(over[worst]), JOINT_NAMES[worst]


def ik_track_stats(model, data, target, damping=1e-3, pos_gain=2.0, dt=0.1,
                   max_iters=2000, tol=1e-3, clip_to_range=False):
    """与 exercises/ex1.ik_track 相同的阻尼最小二乘迭代，额外返回迭代次数与
    单步最大关节增量；clip_to_range 打开时每步把 qpos 投影回关节范围。"""
    site_id = model.site(SITE).id
    original = data.qpos.copy()
    target = np.asarray(target, dtype=np.float64)

    iters, max_qdot, err_norm = max_iters, 0.0, np.inf
    for i in range(max_iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err = target - data.site(SITE).xpos
        err_norm = float(np.linalg.norm(err))
        iters = i + 1
        if err_norm < tol:
            break
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jac = np.vstack([jacp, jacr])
        weighted = np.zeros(6)
        weighted[:3] = pos_gain * err
        qdot = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), weighted)
        qdot = np.clip(qdot, -2.0, 2.0)
        max_qdot = max(max_qdot, float(np.max(np.abs(qdot))))
        data.qvel[:] = 0.0
        data.qpos[:] += qdot * dt
        if clip_to_range:
            data.qpos[:] = np.clip(data.qpos, model.jnt_range[:, 0], model.jnt_range[:, 1])

    solution = data.qpos.copy()
    data.qpos[:] = original
    mujoco.mj_kinematics(model, data)
    mujoco.mj_forward(model, data)
    return solution, err_norm, iters, max_qdot


def solve_chain(model, data, targets, start_qpos, **kwargs):
    """沿轨迹依次求解，每一目标以上一目标的解为初值，得到连续的关节轨迹。"""
    solutions, errors, iters, qdots = [], [], [], []
    guesses = []
    q_guess = start_qpos.copy()
    for target in targets:
        data.qpos[:] = q_guess
        sol, err, it, qdot = ik_track_stats(model, data, target, **kwargs)
        solutions.append(sol)
        errors.append(err)
        iters.append(it)
        qdots.append(qdot)
        guesses.append(q_guess.copy())
        q_guess = sol.copy()
    return (np.array(solutions), np.array(errors), np.array(iters),
            np.array(qdots), np.array(guesses))


def sample_workspace(model, data, rng, samples=20000):
    """在关节范围内均匀采样，统计末端可达点相对底座的位置分布。"""
    lower, upper = model.jnt_range[:, 0], model.jnt_range[:, 1]
    base_pos = data.body("Base").xpos.copy()
    points = np.empty((samples, 3))
    for i in range(samples):
        points[i] = ee_position(model, data, rng.uniform(lower, upper)) - base_pos
    return points


def render_snapshot(model, data, qpos, path, target=None):
    """离屏渲染一张仿真截图，等效于图形窗口截图但不需要显示器。"""
    data.qpos[:] = qpos
    if target is not None:
        data.mocap_pos[0] = np.asarray(target, dtype=np.float64)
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


def summarize(tag, err, it, qdot, sol, model):
    viol, worst = 0.0, "-"
    if sol is not None:
        viol_j = np.array([joint_violation(model, q) for q in sol])
        idx = int(np.argmax(viol_j[:, 0]))
        viol, worst = float(viol_j[idx, 0]), viol_j[idx, 1]
    print(f"{tag}: 平均误差 {err.mean() * 1000:.2f} mm，最大 {err.max() * 1000:.2f} mm，"
          f"平均迭代 {it.mean():.0f}，未收敛 {int((it >= 1999).sum())} 点，"
          f"最大关节越界 {viol:.3f} rad（{worst}）")
    return viol, worst


def main():
    IMAGES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    home = np.array([0.0, -1.57, 1.0, 1.0, 0.0, 0.02239])
    data.qpos[:] = home
    mujoco.mj_forward(model, data)

    # ---------- 1. 默认参数下的 8 字关键点与逆运动学 ----------
    keypoints = build_keypoints()
    sol, err, it, qdot, _ = solve_chain(model, data, keypoints, home)
    reached = np.array([ee_position(model, data, q) for q in sol])

    conds, smins, violations, worst_joints = [], [], [], []
    for q in sol:
        _, s, cond = singular_metrics(model, data, q)
        conds.append(cond)
        smins.append(s[-1])
        v, w = joint_violation(model, q)
        violations.append(v)
        worst_joints.append(w)
    conds, smins = np.array(conds), np.array(smins)
    violations = np.array(violations)
    summarize("默认轨迹", err, it, qdot, sol, model)

    with open(RESULTS_DIR / "ik_keypoints.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "target_x", "target_y", "target_z", "reach_x", "reach_y", "reach_z",
                         "error_m", "iters", "max_qdot", "cond_pos", "sigma_min",
                         "limit_violation", "worst_joint", "q1", "q2", "q3", "q4", "q5", "q6"])
        for i in range(len(keypoints)):
            writer.writerow([i, *keypoints[i], *reached[i], err[i], it[i], qdot[i], conds[i],
                             smins[i], violations[i], worst_joints[i], *sol[i]])

    # ---------- 2. 工作空间与超范围目标 ----------
    rng = np.random.default_rng(7)
    workspace = sample_workspace(model, data, rng)
    radius = np.linalg.norm(workspace, axis=1)
    max_reach = float(radius.max())
    far_target = np.array([0.30 + 1.2 * max_reach, 0.0, 0.25])
    print(f"工作空间最大半径约 {max_reach:.3f} m；取超范围目标 {np.round(far_target, 3)}")

    cases = {
        "默认：宽 0.25，x=0.30": dict(width=0.25, x_offset=0.30),
        "加宽：宽 0.50，x=0.30": dict(width=0.50, x_offset=0.30),
        "前移：宽 0.25，x=0.55": dict(width=0.25, x_offset=0.55),
    }
    sweep = {}
    variant_rows = []
    for name, kwargs in cases.items():
        pts = build_keypoints(**kwargs)
        for clip in (False, True):
            s, e, i_, qd, _ = solve_chain(model, data, pts, home, clip_to_range=clip)
            v, w = summarize(f"{name} / clip={clip}", e, i_, qd, s, model)
            sweep[(name, clip)] = dict(points=pts, sol=s, err=e, it=i_, qdot=qd)
            variant_rows.append([name, clip, e.mean(), e.max(), float(i_.mean()),
                                 int((i_ >= 1999).sum()), v, w])
    with open(RESULTS_DIR / "ik_variants.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case", "clip_to_range", "mean_error_m", "max_error_m", "mean_iters",
                         "not_converged", "limit_violation_rad", "worst_joint"])
        writer.writerows(variant_rows)

    far_rows = []
    for clip in (False, True):
        data.qpos[:] = home
        s, e, i_, qd = ik_track_stats(model, data, far_target, clip_to_range=clip)
        v, w = joint_violation(model, s)
        far_rows.append([float(far_target[0]), clip, e, e, i_, qd, v, w])
        print(f"超范围目标 clip={clip}: 残差 {e * 1000:.1f} mm，迭代 {i_}，关节越界 {v:.3f} rad（{w}）")
    with open(RESULTS_DIR / "ik_unreachable.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["target_x", "clip_to_range", "final_error_m", "iters", "max_qdot",
                         "limit_violation_rad", "worst_joint"])
        for r in far_rows:
            writer.writerow([r[0], r[1], r[2], r[4], r[5], r[6], r[7]])

    # ---------- 2b. 收敛阈值的影响（反映算法精度上限） ----------
    tol_rows = []
    for tol in (1e-2, 1e-3, 1e-4):
        s, e, i_, qd, _ = solve_chain(model, data, keypoints, home, tol=tol, max_iters=10000)
        tol_rows.append([tol, e.mean(), e.max(), float(i_.mean()), int((i_ >= 9999).sum())])
        print(f"tol={tol:g}: 平均误差 {e.mean() * 1000:.3f} mm，最大 {e.max() * 1000:.3f} mm，"
              f"平均迭代 {i_.mean():.0f}，未收敛 {int((i_ >= 9999).sum())} 点")
    with open(RESULTS_DIR / "ik_tolerance.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["tolerance", "mean_error_m", "max_error_m", "mean_iters", "not_converged"])
        writer.writerows(tol_rows)

    # ---------- 2c. 与给定 ik_track 的一致性校验 ----------
    from exercises.ex1 import ik_track
    data.qpos[:] = home
    sol_ref = ik_track(model, data, SITE, keypoints[5])
    data.qpos[:] = home
    sol_own, _, _, _ = ik_track_stats(model, data, keypoints[5])
    delta = float(np.max(np.abs(sol_ref - sol_own)))
    print(f"与 ex1.ik_track 的解最大偏差 {delta:.3e} rad（校验自编采集代码的等价性）")

    # ---------- 3. 阻尼系数对收敛的影响 ----------
    damping_rows = []
    for damping in (1e-6, 1e-4, 1e-3, 1e-2, 1e-1):
        s, e, i_, qd, _ = solve_chain(model, data, keypoints, home, damping=damping)
        damping_rows.append([damping, e.mean(), e.max(), float(i_.mean()), float(qd.max()),
                             int((i_ >= 1999).sum())])
        print(f"damping={damping:g}: 平均误差 {e.mean() * 1000:.2f} mm，平均迭代 {i_.mean():.0f}，"
              f"最大单步关节增量 {qd.max():.3f} rad/s")
    with open(RESULTS_DIR / "ik_damping.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["damping", "mean_error_m", "max_error_m", "mean_iters", "max_qdot", "not_converged"])
        writer.writerows(damping_rows)

    summary = dict(
        max_reach=max_reach,
        far_target=far_target.tolist(),
        default_max_error_m=float(err.max()),
        default_mean_error_m=float(err.mean()),
        default_mean_iters=float(it.mean()),
        default_not_converged=int((it >= 1999).sum()),
        default_limit_violation=float(violations.max()),
        default_violation_points=int((violations > 1e-6).sum()),
        max_cond_pos=float(conds.max()),
        min_sigma_pos=float(smins.min()),
    )
    with open(RESULTS_DIR / "ik_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # ---------- 4. 图：Y-Z 平面与三维轨迹 ----------
    fig = plt.figure(figsize=(9.4, 4.2))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(keypoints[:, 1], keypoints[:, 2], "--", color="tab:gray", lw=1.0, label="关键点连线")
    ax1.scatter(keypoints[:, 1], keypoints[:, 2], s=30, c="tab:blue", label="目标关键点")
    ax1.scatter(reached[:, 1], reached[:, 2], s=22, marker="x", c="tab:red", label="IK 末端解")
    ax1.set_xlabel("y / m")
    ax1.set_ylabel("z / m")
    ax1.set_title("Y-Z 平面（x = 0.30 m）")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax1.set_aspect("equal", adjustable="datalim")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    t = np.linspace(0, 2 * np.pi, 400)
    y, z = get_lemniscate_keypoint(t, a=0.25)
    ax2.plot(np.full_like(t, 0.30), y, z + 0.25, color="tab:gray", lw=1.0)
    ax2.scatter(keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], s=18, c="tab:blue", label="目标")
    ax2.plot(reached[:, 0], reached[:, 1], reached[:, 2], color="tab:red", lw=1.2, label="末端轨迹")
    ax2.set_xlabel("x / m")
    ax2.set_ylabel("y / m")
    ax2.set_zlabel("z / m")
    ax2.set_title("三维空间中的 8 字轨迹")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-ik-trajectory.png", dpi=200)
    plt.close()

    # ---------- 5. 图：逐点误差与位置雅可比条件数 ----------
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    index = np.arange(len(keypoints))
    ax.bar(index, err * 1000, color="tab:blue", alpha=0.75, label="末端位置误差")
    ax.axhline(1.0, color="tab:red", ls="--", lw=1.0, label="收敛阈值 1 mm")
    ax.set_xlabel("关键点序号")
    ax.set_ylabel("末端位置误差 / mm")
    ax.set_ylim(0, max(1.5, err.max() * 1000 * 1.35))
    ax2 = ax.twinx()
    ax2.semilogy(index, conds, "o-", color="tab:orange", ms=4, lw=1.0, label="条件数 cond(J_pos)")
    ax2.set_ylabel("条件数 cond(J_pos)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.set_title("各关键点收敛误差、迭代次数与条件数")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-ik-error.png", dpi=200)
    plt.close()

    # ---------- 6. 图：工作空间采样与不同轨迹参数的残差 ----------
    fig = plt.figure(figsize=(9.4, 4.2))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sub = workspace[:: max(1, len(workspace) // 4000)]
    ax1.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=1, c="lightsteelblue", alpha=0.6, label="可达点采样")
    ax1.scatter(keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], s=14, c="tab:blue", label="8 字关键点")
    ax1.scatter(*far_target, s=70, marker="*", c="tab:red", label="超范围目标")
    ax1.set_xlabel("x / m")
    ax1.set_ylabel("y / m")
    ax1.set_zlabel("z / m")
    ax1.set_title("工作空间采样与目标位置")
    ax1.legend(fontsize=8, loc="upper left")
    ax2 = fig.add_subplot(1, 2, 2)
    groups = [sweep[(name, False)]["err"] * 1000 for name in cases]
    # 兼容 matplotlib 3.8（labels=）与 3.9+（tick_labels=，3.11 起 labels= 已移除）
    ax2.boxplot(groups, showmeans=True)
    ax2.set_xticks(range(1, len(groups) + 1))
    ax2.set_xticklabels(["默认\n宽 0.25", "加宽\n宽 0.50", "前移\nx=0.55"])
    ax2.set_ylabel("末端位置误差 / mm")
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.grid(alpha=0.3, axis="y")
    ax2.set_title("不同轨迹参数的 IK 残差（不限位）")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-ik-workspace.png", dpi=200)
    plt.close()

    # ---------- 7. 仿真截图 ----------
    render_snapshot(model, data, sol[2], IMAGES_DIR / "fig-sim-ik.png", target=keypoints[2])
    print("IK 统计完成，图与数据已写入", IMAGES_DIR, "和", RESULTS_DIR)


if __name__ == "__main__":
    main()
