# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：采集机械臂操作示范，训练并改进目标条件策略。

"""Training script for SO-100 action-chunking imitation learning.

Imports a model from hw3.model and trains it on
state -> action-chunk prediction using the processed zarr dataset.

与模板的差别（对应实验要求 5.2）：
  * 先按**完整轨迹**划分训练 / 验证集，避免相邻帧跨集合泄漏；
  * 归一化统计量只用训练轨迹拟合，验证集复用；
  * 补齐超参数、优化器、学习率调度与单轮训练 / 验证实现；
  * 保存验证损失最低的检查点（含归一化参数与结构超参）。

Usage:
    python scripts/train.py --zarr datasets/processed/single_cube/processed_ee_xyz.zarr \
        --policy obstacle --chunk-size 16 \
        --state-keys state_ee_xyz state_gripper "state_cube[:3]" \
        --action-keys action_ee_xyz action_gripper
"""

from __future__ import annotations

# 直接运行脚本时加载当前实验目录中的模块。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import zarr as zarr_lib
from hw3.dataset import (
    Normalizer,
    SO100ChunkDataset,
    load_and_merge_zarrs,
    load_zarr,
)
from hw3.model import BasePolicy, build_policy
from torch.utils.data import DataLoader, ConcatDataset

# ── 默认超参数（可用命令行覆盖） ──────────────────────────────────────
EPOCHS = 60
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3
VAL_EPISODE_FRACTION = 0.2
GRAD_CLIP_NORM = 1.0
DEFAULT_PROGRESS_HORIZON = 590


# ── 轨迹级划分工具 ────────────────────────────────────────────────────
def episode_slices(episode_ends: np.ndarray) -> list[tuple[int, int]]:
    """把 ``episode_ends`` 展开成每条轨迹的 [start, end) 区间。"""
    starts = np.concatenate(([0], episode_ends[:-1]))
    return [
        (int(s), int(e)) for s, e in zip(starts, episode_ends, strict=True) if int(e) > int(s)
    ]


def subset_by_episodes(
    states: np.ndarray,
    actions: np.ndarray,
    slices: list[tuple[int, int]],
    episode_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按轨迹编号取出子集，并返回重新累计的 ``episode_ends``。"""
    if not episode_ids:
        raise ValueError("episode_ids 为空，无法构建数据集")
    state_parts: list[np.ndarray] = []
    action_parts: list[np.ndarray] = []
    ends: list[int] = []
    running = 0
    for idx in sorted(episode_ids):
        s, e = slices[idx]
        state_parts.append(states[s:e])
        action_parts.append(actions[s:e])
        running += e - s
        ends.append(running)
    return (
        np.concatenate(state_parts, axis=0),
        np.concatenate(action_parts, axis=0),
        np.asarray(ends, dtype=np.int64),
    )


def split_episode_ids(
    n_episodes: int, val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """按固定种子随机划分**完整轨迹**编号（不是按帧划分）。"""
    if n_episodes < 2:
        raise ValueError(
            f"只有 {n_episodes} 条轨迹，无法同时构成训练集与验证集；请再采集示范。"
        )
    n_val = int(round(n_episodes * val_fraction))
    n_val = min(max(n_val, 1), n_episodes - 1)
    perm = torch.randperm(n_episodes, generator=torch.Generator().manual_seed(seed))
    val_ids = sorted(int(i) for i in perm[:n_val].tolist())
    train_ids = sorted(int(i) for i in perm[n_val:].tolist())
    return train_ids, val_ids


def append_extra_data(
    states: np.ndarray,
    actions: np.ndarray,
    ep_ends: np.ndarray,
    extra_paths: list[Path],
    state_keys: list[str] | None,
    action_keys: list[str] | None,
    expected_dims: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """把额外示范（如 DAgger 专家接管数据）追加到训练集。

    DAgger 数据只进入训练集，验证轨迹保持独立。
    """
    n_extra_eps = 0
    for path in extra_paths:
        e_states, e_actions, e_ends = load_zarr(
            path, state_keys=state_keys, action_keys=action_keys
        )
        if (e_states.shape[1], e_actions.shape[1]) != expected_dims:
            raise ValueError(
                f"{path} 的 state/action 维度 {(e_states.shape[1], e_actions.shape[1])} "
                f"与主数据集 {expected_dims} 不一致；请用相同的 --state-keys/--action-keys 预处理。"
            )
        offset = states.shape[0]
        states = np.concatenate([states, e_states], axis=0)
        actions = np.concatenate([actions, e_actions], axis=0)
        ep_ends = np.concatenate([ep_ends, e_ends + offset], axis=0)
        n_extra_eps += len(e_ends)
    return states, actions, ep_ends, n_extra_eps


# ── 训练 / 评估单轮 ──────────────────────────────────────────────────
def train_one_epoch(
    model: BasePolicy,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_samples = 0

    for states, action_chunks in loader:
        states = states.to(device, non_blocking=True)
        action_chunks = action_chunks.to(device, non_blocking=True)

        loss = model.compute_loss(states, action_chunks)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        batch = states.shape[0]
        total_loss += loss.item() * batch
        n_samples += batch

    return total_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate(
    model: BasePolicy,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n_samples = 0

    for states, action_chunks in loader:
        states = states.to(device, non_blocking=True)
        action_chunks = action_chunks.to(device, non_blocking=True)
        loss = model.compute_loss(states, action_chunks)
        total_loss += loss.item() * states.shape[0]
        n_samples += states.shape[0]

    return total_loss / max(n_samples, 1)


def build_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LRScheduler:
    """线性 warmup + 余弦退火，避免小数据集上学习率过大导致发散。"""

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train action-chunking policy.")
    parser.add_argument(
        "--zarr", type=Path, required=True, help="Path to processed .zarr store."
    )
    parser.add_argument(
        "--policy",
        choices=["obstacle", "multitask"],
        default="obstacle",
        help="Policy type: 'obstacle' for single-cube obstacle scene, 'multitask' for multicube (default: obstacle).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=16,
        help="Action chunk horizon H (default: 16).",
    )
    parser.add_argument(
        "--state-keys",
        nargs="+",
        default=None,
        help='State array key specs to concatenate, e.g. state_ee_xyz state_gripper "state_cube[:3]". '
        "Supports column slicing with [:N], [M:], [M:N]. "
        "If omitted, uses the state_key attribute from the zarr metadata.",
    )
    parser.add_argument(
        "--action-keys",
        nargs="+",
        default=None,
        help="Action array key specs to concatenate, e.g. action_ee_xyz action_gripper. "
        "Supports column slicing with [:N], [M:], [M:N]. "
        "If omitted, uses the action_key attribute from the zarr metadata.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--extra-zarr",
        type=Path,
        nargs="*",
        default=[],
        help="额外的专家示范（例如 DAgger 接管数据），只追加到训练集。",
    )
    # ── 训练超参数 ────────────────────────────────────────────────────
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="训练轮数。")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="批大小。")
    parser.add_argument("--lr", type=float, default=LR, help="初始学习率。")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY, help="AdamW 权重衰减。")
    parser.add_argument("--d-model", type=int, default=128, help="MLP 隐层宽度。")
    parser.add_argument("--depth", type=int, default=2, help="MLP 隐层数。")
    parser.add_argument("--dropout", type=float, default=0.0, help="隐层 dropout。")
    parser.add_argument(
        "--goal-dim", type=int, default=3, help="目标 one-hot 维数（multitask 策略）。"
    )
    parser.add_argument(
        "--val-episode-fraction",
        type=float,
        default=VAL_EPISODE_FRACTION,
        help="验证集轨迹占比（按完整轨迹划分）。",
    )
    parser.add_argument(
        "--progress-horizon",
        type=int,
        default=DEFAULT_PROGRESS_HORIZON,
        help="写入检查点的参考轨迹步数，供评估时重建 progress 特征。",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="检查点目录（默认按任务写入 ./checkpoints/<task>/）。",
    )
    parser.add_argument("--tag", type=str, default="", help="附加到检查点文件名的标记。")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── load data ─────────────────────────────────────────────────────
    zarr_paths = [args.zarr]
    if args.extra_zarr:
        zarr_paths.extend(args.extra_zarr)

    if len(zarr_paths) == 1:
        states, actions, ep_ends = load_zarr(
            args.zarr,
            state_keys=args.state_keys,
            action_keys=args.action_keys,
        )
    else:
        print(f"Merging {len(zarr_paths)} zarr stores: {[str(p) for p in zarr_paths]}")
        states, actions, ep_ends = load_and_merge_zarrs(
            zarr_paths,
            state_keys=args.state_keys,
            action_keys=args.action_keys,
        )
    slices = episode_slices(ep_ends)
    print(f"Loaded {states.shape[0]} transitions, {len(slices)} episode(s)")
    print(f"  state_dim={states.shape[1]}, action_dim={actions.shape[1]}")

    # ── 轨迹级 train / val 划分（额外数据只进训练集） ─────────────────
    main_ends = ep_ends
    if len(zarr_paths) > 1:
        # 主数据集单独读取，才能保证验证轨迹只来自主示范。
        main_states, main_actions, main_ends = load_zarr(
            args.zarr, state_keys=args.state_keys, action_keys=args.action_keys
        )
    else:
        main_states, main_actions = states, actions
    main_slices = episode_slices(main_ends)

    train_ids, val_ids = split_episode_ids(
        len(main_slices), args.val_episode_fraction, args.seed
    )
    print(f"Split by episode: train={len(train_ids)} eps, val={len(val_ids)} eps")
    print(f"  val ids = {val_ids}")

    train_states, train_actions, train_ends = subset_by_episodes(
        main_states, main_actions, main_slices, train_ids
    )
    val_states, val_actions, val_ends = subset_by_episodes(
        main_states, main_actions, main_slices, val_ids
    )

    n_extra_eps = 0
    if args.extra_zarr:
        train_states, train_actions, train_ends, n_extra_eps = append_extra_data(
            train_states,
            train_actions,
            train_ends,
            list(args.extra_zarr),
            args.state_keys,
            args.action_keys,
            (states.shape[1], actions.shape[1]),
        )
        print(
            f"Appended {len(args.extra_zarr)} extra store(s) "
            f"({n_extra_eps} episode(s)) to the training set only"
        )

    # ── 只用训练轨迹拟合归一化统计量 ──────────────────────────────────
    normalizer = Normalizer.from_data(train_states, train_actions)

    train_ds = SO100ChunkDataset(
        train_states,
        train_actions,
        train_ends,
        chunk_size=args.chunk_size,
        normalizer=normalizer,
    )
    val_ds = SO100ChunkDataset(
        val_states,
        val_actions,
        val_ends,
        chunk_size=args.chunk_size,
        normalizer=normalizer,
    )
    if len(val_ds) == 0:
        raise ValueError(
            f"验证集没有可用动作块（chunk_size={args.chunk_size} 大于验证轨迹长度）。"
            "请减小 --chunk-size 或增加示范长度。"
        )
    print(
        f"Dataset: train {len(train_ds)} samples / val {len(val_ds)} samples "
        f"(chunk_size={args.chunk_size})"
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False
    )

    # ── model ─────────────────────────────────────────────────────────
    model = build_policy(
        args.policy,
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
        chunk_size=args.chunk_size,
        d_model=args.d_model,
        depth=args.depth,
        dropout=args.dropout,
        goal_dim=args.goal_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = build_scheduler(optimizer, args.epochs, WARMUP_EPOCHS)

    # ── 检查点路径 ────────────────────────────────────────────────────
    action_space = "unknown"
    if args.action_keys:
        for k in args.action_keys:
            base = k.split("[")[0]  # strip column slices
            if base != "action_gripper":
                action_space = base.removeprefix("action_")
                break

    save_name = f"best_model_{action_space}_{args.policy}.pt"

    n_dagger_eps = 0
    for zp in zarr_paths:
        z = zarr_lib.open_group(str(zp), mode="r")
        n_dagger_eps += z.attrs.get("num_dagger_episodes", 0)
    if n_dagger_eps > 0:
        save_name = f"best_model_{action_space}_{args.policy}_dagger{n_dagger_eps}ep.pt"
    if args.tag:
        save_name = save_name.replace(".pt", f"_{args.tag}.pt")

    if args.checkpoint_dir is not None:
        ckpt_dir = args.checkpoint_dir
    elif "multi_cube" in str(args.zarr):
        ckpt_dir = Path("./checkpoints/multi_cube")
    else:
        ckpt_dir = Path("./checkpoints/single_cube")
    save_path = ckpt_dir / save_name
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Hyperparameters: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}, "
        f"wd={args.weight_decay}, d_model={args.d_model}, depth={args.depth}, "
        f"dropout={args.dropout}, chunk={args.chunk_size}"
    )

    # ── training loop ─────────────────────────────────────────────────
    best_val = float("inf")
    best_epoch = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "lr": []}
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        tag = ""
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "normalizer": {
                        "state_mean": normalizer.state_mean,
                        "state_std": normalizer.state_std,
                        "action_mean": normalizer.action_mean,
                        "action_std": normalizer.action_std,
                    },
                    "chunk_size": args.chunk_size,
                    "policy_type": args.policy,
                    "state_keys": args.state_keys,
                    "action_keys": args.action_keys,
                    "state_dim": int(states.shape[1]),
                    "action_dim": int(actions.shape[1]),
                    "d_model": args.d_model,
                    "depth": args.depth,
                    "dropout": args.dropout,
                    "goal_dim": args.goal_dim,
                    "progress_horizon": args.progress_horizon,
                    "val_loss": val_loss,
                    "train_episodes": len(train_ids) + n_extra_eps,
                    "val_episodes": len(val_ids),
                    "train_samples": len(train_ds),
                    "val_samples": len(val_ds),
                    "seed": args.seed,
                },
                save_path,
            )
            tag = " [saved]"

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train {train_loss:.6f} | val {val_loss:.6f} | lr {current_lr:.2e}{tag}"
        )

    elapsed = time.perf_counter() - t_start

    history["best_val"] = best_val
    history["best_epoch"] = best_epoch
    history["epochs"] = args.epochs
    history["seconds"] = elapsed
    history["hyperparameters"] = {
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "d_model": args.d_model,
        "depth": args.depth,
        "dropout": args.dropout,
        "chunk_size": args.chunk_size,
        "seed": args.seed,
        "train_episodes": len(train_ids) + n_extra_eps,
        "val_episodes": len(val_ids),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
    }
    history_path = save_path.with_suffix(".history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"\nBest val loss: {best_val:.6f} (epoch {best_epoch})")
    print(f"Checkpoint: {save_path}")
    print(f"History:    {history_path}")
    print(f"Training time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
