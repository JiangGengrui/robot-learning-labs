# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：通过示范数据学习机械臂抓取与目标条件控制。

"""Model definitions for SO-100 imitation policies.

两种策略都采用「状态 → 动作块」的 MLP 结构：

    state(B, D) --trunk--> hidden(B, H) --head--> (B, chunk_size * A)
                                              --> reshape (B, chunk_size, A)

动作块的每个分量为对应未来时刻的归一化动作增量，训练目标为均方误差。
"""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
import torch.nn.functional as F
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Compute training loss for a batch."""
        raise NotImplementedError

    @abc.abstractmethod
    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""
        raise NotImplementedError


class _ChunkMLP(BasePolicy):
    """共享的 MLP 主干：状态向量映射为长度为 chunk_size 的动作块。"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dim: int = 128,
        depth: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        if state_dim <= 0 or action_dim <= 0 or chunk_size <= 0:
            raise ValueError("state_dim / action_dim / chunk_size 必须为正")
        if depth < 1:
            raise ValueError("depth 至少为 1")

        self.hidden_dim = hidden_dim
        self.depth = depth

        layers: list[nn.Module] = []
        in_dim = state_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, chunk_size * action_dim)

        # 输出层小初始化：初始预测接近 0（即归一化后的平均动作），训练更稳定。
        nn.init.uniform_(self.head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.head.bias)

    # ── 构造 ──────────────────────────────────────────────────────────
    def _encode(self, state: torch.Tensor) -> torch.Tensor:
        return self.trunk(state)

    def _predict(self, state: torch.Tensor) -> torch.Tensor:
        if state.dim() != 2:
            raise ValueError(f"state 需为 (B, state_dim)，实际 {tuple(state.shape)}")
        if state.shape[1] != self.state_dim:
            raise ValueError(
                f"state 维度不符：期望 {self.state_dim}，实际 {state.shape[1]}"
            )
        hidden = self._encode(state)
        flat = self.head(hidden)
        return flat.view(-1, self.chunk_size, self.action_dim)

    # ── 接口实现 ──────────────────────────────────────────────────────
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return predicted action chunk of shape (B, chunk_size, action_dim)."""
        return self._predict(state)

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        pred = self._predict(state)
        if pred.shape != action_chunk.shape:
            raise ValueError(
                "预测与标签形状不一致："
                f"{tuple(pred.shape)} vs {tuple(action_chunk.shape)}"
            )
        if not torch.isfinite(pred).all():
            raise FloatingPointError("策略输出出现非有限值")
        return F.mse_loss(pred, action_chunk)

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        return self._predict(state)


# 单方块（带障碍物）场景策略。
class ObstaclePolicy(_ChunkMLP):
    """Predicts action chunks with an MSE loss.

    A simple MLP that maps a state vector to a flat action chunk
    (chunk_size * action_dim) and reshapes to (B, chunk_size, action_dim).
    """


# 多方块目标条件策略。
class MultiTaskPolicy(_ChunkMLP):
    """Goal-conditioned policy for the multicube scene.

    与 ObstaclePolicy 共享主干，但额外从状态向量的末尾取出目标 one-hot
    （``state_goal``），通过 FiLM 调制主干特征，使同一网络可以按目标选择
    红 / 绿 / 蓝方块。FiLM 层零初始化，因此训练初期等价于普通 MLP。
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dim: int = 128,
        depth: int = 2,
        dropout: float = 0.0,
        goal_dim: int = 3,
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dim=hidden_dim,
            depth=depth,
            dropout=dropout,
        )
        self.goal_dim = int(goal_dim)
        if self.goal_dim > 0:
            if self.goal_dim > state_dim:
                raise ValueError("goal_dim 不能大于 state_dim")
            self.goal_embed = nn.Sequential(
                nn.Linear(self.goal_dim, hidden_dim),
                nn.GELU(),
            )
            self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        else:
            self.goal_embed = None
            self.film = None

    def _encode(self, state: torch.Tensor) -> torch.Tensor:
        hidden = self.trunk(state)
        if self.film is None:
            return hidden
        goal = state[:, -self.goal_dim :]
        scale, shift = self.film(self.goal_embed(goal)).chunk(2, dim=-1)
        return hidden * (1.0 + torch.tanh(scale)) + shift


PolicyType: TypeAlias = Literal["obstacle", "multitask"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int = 16,
    d_model: int = 128,
    depth: int = 2,
    dropout: float = 0.0,
    goal_dim: int = 3,
) -> BasePolicy:
    """构造策略。训练脚本与 ``hw3.eval_utils.load_checkpoint`` 使用同一签名，
    以保证保存 / 重建的结构完全一致。"""
    if policy_type == "obstacle":
        return ObstaclePolicy(
            action_dim=action_dim,
            state_dim=state_dim,
            chunk_size=chunk_size,
            hidden_dim=d_model,
            depth=depth,
            dropout=dropout,
        )
    if policy_type == "multitask":
        return MultiTaskPolicy(
            action_dim=action_dim,
            state_dim=state_dim,
            chunk_size=chunk_size,
            hidden_dim=d_model,
            depth=depth,
            dropout=dropout,
            goal_dim=goal_dim,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
