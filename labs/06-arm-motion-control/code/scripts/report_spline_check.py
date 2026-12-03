# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 报告数据采集脚本 2：五次时间缩放的边界条件与平滑性校验
#
# 运行（在 code/ 目录下）：python scripts/report_spline_check.py

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import __init__  # noqa: F401  (把 code/ 加入 sys.path，便于导入 exercises 包)
from exercises.ex2 import generate_quintic_spline_waypoints, pid_control

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

IMAGES_DIR = Path(__file__).resolve().parents[2] / "images"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def time_scaling(s):
    """五次多项式时间缩放 f(s)=10s^3-15s^4+6s^5 及其一、二阶导数。"""
    s = np.asarray(s, dtype=np.float64)
    f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    df = 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4
    d2f = 60 * s - 180 * s ** 2 + 120 * s ** 3
    return f, df, d2f


def analyze_spline(start, end, num_points=101):
    """对比解析导数与数值差分，检查起止点速度、加速度是否为零。"""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    waypoints = generate_quintic_spline_waypoints(start, end, num_points)
    s = np.linspace(0.0, 1.0, num_points)
    ds = s[1] - s[0]
    f, df, d2f = time_scaling(s)
    delta = end - start

    v_num = np.gradient(waypoints, ds, axis=0)
    a_num = np.gradient(v_num, ds, axis=0)
    v_ana = np.outer(df, delta)
    a_ana = np.outer(d2f, delta)

    stats = dict(
        num_points=num_points,
        endpoint_error_start=float(np.max(np.abs(waypoints[0] - start))),
        endpoint_error_end=float(np.max(np.abs(waypoints[-1] - end))),
        start_speed=float(np.max(np.abs(v_ana[0]))),
        end_speed=float(np.max(np.abs(v_ana[-1]))),
        start_accel=float(np.max(np.abs(a_ana[0]))),
        end_accel=float(np.max(np.abs(a_ana[-1]))),
        peak_speed=float(np.max(np.abs(v_ana))),
        peak_accel=float(np.max(np.abs(a_ana))),
        peak_speed_at_s=float(s[np.argmax(np.abs(v_ana[:, 1]))]),
        peak_accel_at_s=float(s[np.argmax(np.abs(a_ana[:, 1]))]),
        max_speed_diff=float(np.max(np.abs(v_num - v_ana))),
        max_accel_diff=float(np.max(np.abs(a_num - a_ana))),
        analytic_peak_speed_factor=1.875,
        analytic_peak_accel_factor=5.7735,
    )
    return s, waypoints, v_ana, a_ana, stats


def main():
    IMAGES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    start = np.array([0.30, -0.25, 0.25])
    end = np.array([0.30, 0.25, 0.25])
    s, waypoints, velocity, accel, stats = analyze_spline(start, end)

    print("起止点位置误差：", f"{stats['endpoint_error_start']:.2e} / {stats['endpoint_error_end']:.2e} m")
    print("起止点归一化速度：", f"{stats['start_speed']:.2e} / {stats['end_speed']:.2e}（理论 0）")
    print("起止点归一化加速度：", f"{stats['start_accel']:.2e} / {stats['end_accel']:.2e}（理论 0）")
    print(f"归一化峰值速度 {stats['peak_speed']:.4f}（s={stats['peak_speed_at_s']:.2f}，"
          f"理论 1.875*|d|={1.875 * 0.5:.4f}）")
    print(f"归一化峰值加速度 {stats['peak_accel']:.4f}（s={stats['peak_accel_at_s']:.2f}，"
          f"理论 5.7735*|d|={5.7735 * 0.5:.4f}）")
    print(f"解析导数与数值差分最大偏差：速度 {stats['max_speed_diff']:.2e}，加速度 {stats['max_accel_diff']:.2e}")

    # 若单段执行时间为 T，则实际峰值速度/加速度按 1/T、1/T² 放大
    stats["T_example"] = 0.4
    stats["peak_speed_T"] = stats["peak_speed"] / stats["T_example"]
    stats["peak_accel_T"] = stats["peak_accel"] / stats["T_example"] ** 2
    print(f"若单段执行时间 T=0.4 s：峰值速度 {stats['peak_speed_T']:.3f} m/s，"
          f"峰值加速度 {stats['peak_accel_T']:.3f} m/s^2")

    with open(RESULTS_DIR / "spline_check.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    # PID 单元测试：纯比例、含积分、含积分限幅
    unit = dict(
        p_only=pid_control(np.array([[0.1, -0.2]]), 0.01, Kp=2.0, Ki=0.0, Kd=1.0).tolist(),
        pi=pid_control(np.array([[0.1, -0.2], [0.1, -0.2]]), 0.01, Kp=2.0, Ki=10.0, Kd=0.0).tolist(),
        pi_clamped=pid_control(np.array([[0.1, -0.2], [0.1, -0.2]]), 0.01, Kp=2.0, Ki=10.0, Kd=0.0,
                               integral_limit=0.001).tolist(),
        d_only=pid_control(np.array([[0.3, 0.0], [0.1, 0.0]]), 0.01, Kp=0.0, Ki=0.0, Kd=1.0).tolist(),
    )
    with open(RESULTS_DIR / "pid_unit_test.json", "w", encoding="utf-8") as fh:
        json.dump(unit, fh, ensure_ascii=False, indent=2)
    print("PID 单元测试（误差 0.1/-0.2，dt=0.01，Kp=2，Kd=1）：", unit["p_only"])
    print("加积分（Ki=10，两点历史）：", unit["pi"], "，积分限幅 0.001 后：", unit["pi_clamped"])

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2))
    axes[0].plot(s, waypoints[:, 1], lw=1.8, label="五次插值")
    axes[0].plot(s, start[1] + (end[1] - start[1]) * s, "--", lw=1.0, label="线性插值")
    axes[0].set_xlabel("归一化时间 s")
    axes[0].set_ylabel("y / m")
    axes[0].set_title("位置轨迹")
    axes[0].legend(fontsize=8)
    axes[1].plot(s, velocity[:, 1], lw=1.8, label="五次插值")
    axes[1].plot(s, np.full_like(s, end[1] - start[1]), ":", lw=1.2, color="tab:red", label="线性插值（跳变）")
    axes[1].set_xlabel("归一化时间 s")
    axes[1].set_ylabel("归一化速度 df/ds")
    axes[1].set_title("速度：两端为 0，峰值 1.875Δ")
    axes[1].legend(fontsize=8)
    axes[2].plot(s, accel[:, 1], lw=1.8)
    axes[2].axhline(0.0, color="tab:gray", lw=0.8, ls="--")
    axes[2].set_xlabel("归一化时间 s")
    axes[2].set_ylabel("归一化加速度 d²f/ds²")
    axes[2].set_title("加速度：两端为 0，峰值 5.77Δ")
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-quintic.png", dpi=200)
    plt.close()

    # 16 段拼接的完整 8 字轨迹
    from exercises.ex1 import build_keypoints

    keypoints = build_keypoints()
    dense = []
    for k in range(len(keypoints) - 1):
        dense.append(generate_quintic_spline_waypoints(keypoints[k], keypoints[k + 1], 20))
    dense = np.vstack(dense)
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    ax.plot(dense[:, 1], dense[:, 2], lw=1.6, color="tab:blue", label="五次插值轨迹")
    ax.scatter(keypoints[:, 1], keypoints[:, 2], s=26, c="tab:red", zorder=3, label="关键点")
    ax.set_xlabel("y / m")
    ax.set_ylabel("z / m")
    ax.set_title("16 段五次插值拼接的 8 字轨迹")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-quintic-path.png", dpi=200)
    plt.close()
    print("五次插值校验完成，图与数据已写入", IMAGES_DIR, "和", RESULTS_DIR)


if __name__ == "__main__":
    main()
