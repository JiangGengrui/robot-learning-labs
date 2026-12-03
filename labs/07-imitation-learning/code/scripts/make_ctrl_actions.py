# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：把动作定义为「控制目标增量」，避免把伺服滞后当成动作。

"""Build a processed zarr whose joint action is the **control-target increment**.

``compute_actions.py`` 的 joints 动作空间使用「实际关节角差分」
``q[t+1] - q[t]``。位置伺服存在滞后，实际角差分明显小于下发的目标增量，
直接把实际差分当作动作会让闭环执行「推力不足」。实验手册 3.2 明确提醒
这一点。本脚本改用原始示范中记录的 ``state_ctrl``（关节位置伺服目标）：

    a_joints[t] = ctrl[t+1] - ctrl[t]

其余字段（状态、夹爪动作、进度、episode_ends）与 ``compute_actions.py``
保持一致，因此 ``train.py`` / ``eval.py`` 无需改动。

Usage:
    python scripts/make_ctrl_actions.py \
        --input datasets/raw/single_cube/v4/single_cube_scripted.zarr \
        --output datasets/processed/single_cube/processed_ctrl.zarr
"""

from __future__ import annotations

# 直接运行脚本时加载当前实验目录中的模块。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import numpy as np
import zarr

RENAME = {
    "state_ee": "state_ee_full",
    "pos_cube_red": "original_pos_cube_red",
    "pos_cube_green": "original_pos_cube_green",
    "pos_cube_blue": "original_pos_cube_blue",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint actions from control targets.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    src = zarr.open_group(str(args.input), mode="r")
    data = src["data"]
    ep_ends = np.asarray(src["meta"]["episode_ends"])
    n_steps = int(ep_ends[-1])

    arrays = {k: np.asarray(data[k][:n_steps]) for k in data}
    if "state_ctrl" not in arrays:
        raise SystemExit(
            "原始数据缺少 state_ctrl；请用带 state_ctrl 记录的采集脚本重新录制。"
        )
    ctrl = arrays["state_ctrl"][:, :5].astype(np.float64)

    starts = np.concatenate(([0], ep_ends[:-1]))
    ctrl_delta_parts = []
    keep_parts = []
    new_ends = []
    running = 0
    for s, e in zip(starts, ep_ends):
        s, e = int(s), int(e)
        if e - s < 2:
            continue
        ctrl_delta_parts.append((ctrl[s + 1 : e] - ctrl[s : e - 1]).astype(np.float32))
        keep_parts.append(np.arange(s, e - 1))
        running += e - s - 1
        new_ends.append(running)

    action_joints = np.concatenate(ctrl_delta_parts, axis=0)
    keep = np.concatenate(keep_parts)

    out = zarr.open_group(str(args.output), mode="w", zarr_format=3)
    odata = out.require_group("data")
    ometa = out.require_group("meta")
    comp = (zarr.codecs.Blosc(cname="zstd", clevel=3, shuffle=2),)

    odata.create_array("state_joints", data=arrays["state_joints"][keep][:, :5], compressors=comp)
    odata.create_array("action_joints", data=action_joints, compressors=comp)
    for key in ("state_gripper", "action_gripper", "state_progress"):
        if key in arrays:
            name = "action_gripper" if key == "action_gripper" else key
            odata.create_array(name, data=arrays[key][keep], compressors=comp)
    for key, arr in arrays.items():
        if key in ("state_joints", "state_ctrl", "action_gripper", "state_gripper", "state_progress"):
            continue
        dest = RENAME.get(key, key)
        odata.create_array(dest, data=arr[keep], compressors=comp)

    ometa.create_array("episode_ends", data=np.asarray(new_ends, dtype=np.int64), compressors=comp)
    for k, v in src.attrs.items():
        out.attrs[k] = v
    out.attrs["action_space"] = "joints_ctrl"
    out.attrs["action_spec"] = "delta_ctrl(5) —— 位置伺服目标增量"
    out.attrs["state_key"] = "state_joints"
    out.attrs["action_key"] = "action_joints"
    out.attrs["num_transitions"] = int(action_joints.shape[0])
    out.attrs["num_episodes"] = len(new_ends)
    print(
        f"wrote {action_joints.shape[0]} transitions / {len(new_ends)} episodes "
        f"| |Δctrl| mean = {np.abs(action_joints).mean():.4f} "
        f"vs |Δq| = {np.abs(np.diff(arrays['state_joints'][:, :5], axis=0)).mean():.4f}"
    )
    print("->", args.output)


if __name__ == "__main__":
    main()
