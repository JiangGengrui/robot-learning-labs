# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 报告数据采集脚本 4：读取 PPO 训练曲线，并在固定随机目标上评估策略的末端误差、成功率与推理耗时。
#
# 运行（在 code/ 目录下）：
#   python scripts/report_ppo_eval.py --model logs/so100_tracking/so100_tracking_1/model_400 --episodes 20

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from env.so100_tracking_env import SO100TrackEnv  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

IMAGES_DIR = ROOT.parent / "images"
RESULTS_DIR = ROOT.parent / "results"
XML = ROOT / "so101_gym" / "assets" / "so100_pos_ctrl.xml"


def read_curve(run_dir):
    """从 TensorBoard 事件文件读取训练曲线。"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    tag_rew = next((t for t in tags if t.endswith("rollout/ep_rew_mean")), None)
    tag_err = next((t for t in tags if t.endswith("ep_ee_tracking_error")), None)
    tag_len = next((t for t in tags if t.endswith("rollout/ep_len_mean")), None)
    out = {}
    for name, tag in (("rew", tag_rew), ("err", tag_err), ("len", tag_len)):
        if tag is None:
            out[name] = ([], [])
            continue
        ev = acc.Scalars(tag)
        out[name] = ([e.step for e in ev], [e.value for e in ev])
    return out, tags


def main():
    p = argparse.ArgumentParser(description="PPO 策略评估与曲线导出")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--run", type=Path, default=None, help="TensorBoard 运行目录；默认取模型所在目录")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=9001)
    p.add_argument("--threshold", type=float, default=0.03, help="成功率阈值（m）")
    a = p.parse_args()

    IMAGES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    run_dir = a.run or a.model.parent
    curve, tags = read_curve(run_dir)
    print("TensorBoard 标量 tag 共", len(tags), "个；曲线点数", len(curve["rew"][0]))

    model = PPO.load(str(a.model), device="cpu")
    env = SO100TrackEnv(XML, render_mode=None)

    rows, series = [], []
    t_predict = []
    try:
        for i in range(a.episodes):
            seed = a.seed + i
            np.random.seed(seed)                     # 固定初始构型与随机目标
            obs, _ = env.reset(seed=seed)
            target = env.data.mocap_pos[0].copy()
            q0 = env.data.qpos.copy()
            errs = []
            t0 = time.perf_counter()
            while True:
                tp0 = time.perf_counter()
                action, _ = model.predict(obs, deterministic=True)
                t_predict.append(time.perf_counter() - tp0)
                obs, _, term, trunc, info = env.step(action)
                errs.append(float(info["ee_tracking_error"]))
                if term or trunc:
                    break
            wall = time.perf_counter() - t0
            errs = np.array(errs)
            rows.append(dict(episode=i + 1, seed=seed,
                             target_x=float(target[0]), target_y=float(target[1]),
                             target_z=float(target[2]),
                             mean_err_mm=float(errs.mean() * 1000),
                             final_err_mm=float(errs[-1] * 1000),
                             min_err_mm=float(errs.min() * 1000),
                             success=int(errs[-1] <= a.threshold),
                             wall_s=float(wall)))
            series.append(errs)
            print(f"回合 {i + 1:2d}: 目标 ({target[0]:.3f},{target[1]:.3f},{target[2]:.3f}) "
                  f"平均误差 {errs.mean() * 1000:6.1f} mm，最终 {errs[-1] * 1000:6.1f} mm，"
                  f"成功 {rows[-1]['success']}")
    finally:
        env.close()

    mean_err = np.array([r["mean_err_mm"] for r in rows])
    final_err = np.array([r["final_err_mm"] for r in rows])
    success = np.array([r["success"] for r in rows])
    summary = dict(model=str(a.model), episodes=a.episodes, seed=a.seed,
                   threshold_m=a.threshold,
                   mean_err_mm=float(mean_err.mean()),
                   median_err_mm=float(np.median(mean_err)),
                   final_err_mean_mm=float(final_err.mean()),
                   final_err_median_mm=float(np.median(final_err)),
                   success_rate=float(success.mean()),
                   predict_us=float(np.mean(t_predict) * 1e6),
                   predict_us_p95=float(np.percentile(t_predict, 95) * 1e6),
                   steps_per_episode=int(len(series[0])),
                   control_hz=1.0 / env.ctrl_timestep,
                   sim_timestep_s=float(env.sim_timestep),
                   ctrl_decimation=int(env.ctrl_decimation))
    print(f"平均误差 {summary['mean_err_mm']:.1f} mm；最终误差中位数 "
          f"{summary['final_err_median_mm']:.1f} mm；成功率 {summary['success_rate']:.0%}；"
          f"推理耗时 {summary['predict_us']:.1f} us/步")

    with open(RESULTS_DIR / "ppo_eval.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS_DIR / "ppo_eval.json", "w", encoding="utf-8") as fh:
        json.dump(dict(summary=summary, episodes=rows,
                       curve={k: dict(steps=v[0], values=v[1]) for k, v in curve.items()}),
                  fh, ensure_ascii=False, indent=2)

    # ---------- 图 1：训练曲线 ----------
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True)
    if curve["rew"][0]:
        axes[0].plot(curve["rew"][0], curve["rew"][1], lw=1.2, color="tab:blue")
        axes[0].set_ylabel("回合平均奖励")
    if curve["err"][0]:
        axes[1].plot(curve["err"][0], np.array(curve["err"][1]) * 1000, lw=1.2, color="tab:red")
        axes[1].set_ylabel("回合平均末端误差 / mm")
        axes[1].set_yscale("log")
    axes[1].set_xlabel("PPO 迭代次数")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    axes[0].set_title("PPO 训练曲线（单环境，控制周期 0.1 s）", fontsize=10)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-ppo-curve.png", dpi=200)
    plt.close()

    # ---------- 图 2：评估结果 ----------
    fig = plt.figure(figsize=(9.0, 5.6))
    ax1 = fig.add_subplot(2, 1, 1)
    x = np.arange(1, a.episodes + 1)
    ax1.bar(x - 0.2, mean_err, width=0.4, label="回合平均误差", color="tab:blue", alpha=0.85)
    ax1.bar(x + 0.2, final_err, width=0.4, label="回合最终误差", color="tab:orange", alpha=0.85)
    ax1.axhline(a.threshold * 1000, color="tab:red", ls="--", lw=0.9, label="成功率阈值 30 mm")
    ax1.set_ylabel("末端误差 / mm")
    ax1.set_xticks(x)
    ax1.set_xlabel("回合")
    ax1.set_title(f"PPO 策略在 {a.episodes} 个固定随机目标上的评估", fontsize=10)
    ax1.grid(alpha=0.3, axis="y")
    ax1.legend(fontsize=8, ncol=3)

    ax2 = fig.add_subplot(2, 1, 2)
    order = np.argsort(final_err)
    for k in [order[0], order[len(order) // 2], order[-1]]:
        ax2.plot(np.arange(1, len(series[k]) + 1), series[k] * 1000, lw=1.2,
                 label=f"回合 {k + 1}（最终 {final_err[k]:.1f} mm）")
    ax2.set_xlabel("控制步（每步 0.1 s）")
    ax2.set_ylabel("末端距离误差 / mm")
    ax2.set_yscale("log")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "fig-ppo-eval.png", dpi=200)
    plt.close()
    print("评估完成，图与数据已写入", IMAGES_DIR, "和", RESULTS_DIR)


if __name__ == "__main__":
    main()
