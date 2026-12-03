# 报告数据采集脚本 5：对比“无约束 DLS 逆解”与“关节限位投影 DLS 逆解”的
# 逐点残差与限位越界量，生成 fig-ik-limit.png。数据来自 results/ik_keypoints.csv
# 与 results/ik_limited.csv（分别由 report_ik_metrics.py、report_pid_metrics.py 生成）。

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
IMAGES_DIR = ROOT / "images"


def load(name):
    with open(RESULTS_DIR / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


free = load("ik_keypoints.csv")
lim = load("ik_limited.csv")

idx = np.arange(len(free))
err_free = np.array([float(r["error_m"]) for r in free]) * 1000
viol_free = np.array([float(r["limit_violation"]) for r in free])
err_lim = np.array([float(r["res_lim_m"]) for r in lim]) * 1000
viol_lim = np.array([float(r["viol_lim_rad"]) for r in lim])

fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.4), sharex=True)
axes[0].bar(idx - 0.2, err_free, width=0.4, label="无约束 DLS", color="tab:blue", alpha=0.85)
axes[0].bar(idx + 0.2, np.maximum(err_lim, 1e-3), width=0.4, label="限位投影 DLS",
            color="tab:green", alpha=0.85)
axes[0].set_ylabel("末端残差 / mm")
axes[0].set_yscale("log")
axes[0].axhline(1.0, color="tab:red", ls="--", lw=0.9, label="收敛阈值 1 mm")
axes[0].legend(fontsize=8, ncol=3)
axes[0].grid(alpha=0.3, which="both", axis="y")
axes[0].set_title("关节限位处理方式对逆解残差与可行性的影响", fontsize=10)

axes[1].bar(idx, viol_free, color="tab:orange", alpha=0.85, label="无约束 DLS 越界量")
axes[1].plot(idx, viol_lim, "o-", ms=3, lw=1.0, color="tab:green", label="限位投影 DLS 越界量")
axes[1].set_ylabel("关节限位越界 / rad")
axes[1].set_xlabel("关键点序号")
axes[1].set_xticks(idx)
axes[1].grid(alpha=0.3, axis="y")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "fig-ik-limit.png", dpi=200)
plt.close()

print(f"无约束：残差均值 {err_free.mean():.2f} mm，越界点 {int((viol_free > 1e-6).sum())}/{len(idx)}，"
      f"最大越界 {viol_free.max():.3f} rad")
print(f"限位投影：残差均值 {err_lim.mean():.2f} mm，越界点 {int((viol_lim > 1e-6).sum())}/{len(idx)}，"
      f"最大越界 {viol_lim.max():.3f} rad")
