# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 实验效果：在仿真中实现机械臂轨迹跟踪、PID 控制和策略控制。

import sys
from pathlib import Path

import numpy as np

# 把 code/ 加入 sys.path，使 `scripts` 包可被导入。
# 不能只写 `import __init__`：那种写法只有在 scripts/ 已位于 sys.path 时（从 scripts/*.py 启动）
# 才能解析到 scripts/__init__.py；而手册 6.2 的自检命令是从 code/ 直接 `import env...`，
# 此时 sys.path 里没有 scripts/，会抛 ModuleNotFoundError: No module named '__init__'。
_CODE_ROOT = str(Path(__file__).resolve().parents[1])
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from scripts.utils import quat_mul, quat_conjugate, quat_normalize, rot_mat_to_quat

"""
# Important note:
# In physical simulations in Python, it is necessary to correctly modify the values in arrays which are attributes
# of the data object. Be careful to modify the arrays in-place (e.g., using slicing array[:] = new_array) rather than overwriting the
# entire array reference, otherwise the physics engine will not see your changes!
"""

def reset_robot(default_qpos: np.ndarray) -> np.ndarray:
    """
    TODO: Implement robot reset to its default joint positions with some small uniform noise (-0.5, 0.5).
    You can add random noise to the default joint positions using np.random.uniform.
    
    Inputs:
    - default_qpos: np.ndarray. The default joint positions. Dimensionality: 1D array, Shape: (num_joints,).

    Returns:
    - reset_qpos: np.ndarray. The joint positions to reset the robot to. Dimensionality: 1D array, Shape: (num_joints,).
    """
    default_qpos = np.asarray(default_qpos, dtype=np.float64).ravel()
    # 每个关节叠加 U(-0.5, 0.5) 噪声，保证每回合初始构型不同
    noise = np.random.uniform(-0.5, 0.5, size=default_qpos.shape)
    q = default_qpos + noise
    # 关节范围检查（手册 6.2 第 1 条要求观察并记录处理）：
    #   模型限位为 ±1.92 / [-3.32, 0.174] / [-0.174, 3.14] / ±1.66 / ±2.79 / [-0.174, 1.75]，
    #   默认构型 [0, -1.57, 1.0, 1.0, 0, 0.02239] 叠加 ±0.5 后，前 5 个关节恒在限位内，
    #   只有夹爪 Jaw（默认 0.02239，下限 -0.174）可能越下限，最大越界 0.02239-0.5-(-0.174)=0.304 rad，
    #   按均匀分布约 30% 的回合会发生。
    # 处理方式：这里不做裁剪，交由 MuJoCo 的关节限位约束在首个仿真步内把它推回可行域。
    #   理由：Jaw 位于 ee_site 的下游，越界不改变末端位置，也不改变 5 自由度定位任务；
    #   若在此处裁剪，则会改变观测第 6 维，使已记录的全部 PPO 评估结果无法复现。
    return q
    


def reset_target_position(base_pos: np.ndarray) -> np.ndarray:
    """
    TODO: Sample and compute a new random target position relative to the base from uniform distribution.
    The ranges for the uniform distribution are given by the following arrays:
    - x: [0.2, 0.4]
    - y: [-0.2, 0.2]
    - z: [0.1, 0.4]

    Inputs:
    - base_pos: np.ndarray. The 3D position of the robot's base. Dimensionality: 1D array, Shape: (3,).
    
    Returns:
    - target_pos: np.ndarray. The 3D position of the target relative to the base. Dimensionality: 1D array, Shape: (3,).
    """
    base_pos = np.asarray(base_pos, dtype=np.float64).ravel()
    low = np.array([0.2, -0.2, 0.1], dtype=np.float64)
    high = np.array([0.4, 0.2, 0.4], dtype=np.float64)
    # 相对基座的随机偏移，落到世界坐标后正好是机械臂前方的工作空间
    offset = np.random.uniform(low=low, high=high)
    return base_pos + offset


def process_action(action: np.ndarray, jnt_range: np.ndarray) -> np.ndarray:
    """
    TODO: Convert normalized actions [-1, 1] to target joint positions.
    
    You should map the normalized action [-1, 1] to the actual joint range defined by jnt_range. The mapping should be linear,
    where -1 corresponds to the lower limit of the joint and 1 corresponds to the upper limit of the joint, 
    and 0 corresponds to the midpoint of the joint range.

    Inputs:
    - action: np.ndarray. Normalized actions from the policy. Dimensionality: 1D array, Shape: (num_joints,).
    - jnt_range: np.ndarray. Lower and upper limits for joints. Dimensionality: 2D array, Shape: (num_joints, 2).

    Returns:
    - target_qpos: np.ndarray. Target joint positions to apply as control. Dimensionality: 1D array, Shape: (num_joints,).
    """
    action = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
    ranges = np.asarray(jnt_range, dtype=np.float64)[: action.size]
    mid = 0.5 * (ranges[:, 0] + ranges[:, 1])
    half = 0.5 * (ranges[:, 1] - ranges[:, 0])
    # -1 -> 下限，0 -> 中点，+1 -> 上限
    return mid + action * half


def compute_reward(ee_tracking_error: float) -> float:
    """
    TODO: 
    Calculate the reward based on the distance (error) to the target. 
    奖励可以分为稠密奖励和稀疏奖励。 
    In reward design, it is often useful to combine these approaches. 
    We do not expect you to take into account any advanced reward engineering in this exercise, such as penalizing large velocity and acceleration.
    可以自行设计奖励函数并对比实验结果。

    Descrtion of the reward function:
    - dense_reward = exp(-2 * ee_tracking_error)
    - sparse_reward = 1.0 if ee_tracking_error < 0.005 else 0.0
    - reward = dense_reward + sparse_reward

    Inputs:
    - ee_tracking_error: float. Distance between end-effector and target point. Dimensionality: scalar

    Returns:
    - reward: float. The computed reward based on the tracking error. Dimensionality: scalar
    """
    ee_tracking_error = float(ee_tracking_error)
    # 稠密项：误差越小奖励越高，光滑可导，便于策略梯度学习
    dense_reward = float(np.exp(-2.0 * ee_tracking_error))
    # 稀疏项：进入 5mm 内给一次性奖励，强化“精确到达”
    sparse_reward = 1.0 if ee_tracking_error < 0.005 else 0.0
    return dense_reward + sparse_reward


def get_obs(qpos: np.ndarray, ee_pos_w: np.ndarray, ee_rot_w: np.ndarray, base_pos_w: np.ndarray, base_rot_w: np.ndarray, target_pos_w: np.ndarray) -> np.ndarray:
    """
    TODO: Extract the observation vector from the environment robot state variables. 

     Note that in Mujoco, states can be directly accessed in the world frame. But for policy genealization, it is important to represent 
     the states in the robot's base frame instead of the world frame, so that the policy can be invariant to the robot's absolute position in the world.
    
    Inputs:
    - qpos: np.ndarray. Current joint positions. Dimensionality: 1D array, Shape: (num_joints,).
    - ee_pos_w: np.ndarray. Current end-effector 3D position in world frame. Dimensionality: 1D array, Shape: (3,).
    - ee_rot_w: np.ndarray. Current end-effector 3D rotation matrix in world frame. Dimensionality: 2D array, Shape: (3, 3).
    - base_pos_w: np.ndarray. Current base 3D position in world frame. Dimensionality: 1D array, Shape: (3,).
    - base_rot_w: np.ndarray. Current base 3D rotation matrix in world frame. Dimensionality: 2D array, Shape: (3, 3).
    - target_pos_w: np.ndarray. Current target 3D position in world frame. Dimensionality: 1D array, Shape: (3,).

    Returns:
    - obs: np.ndarray. The observation vector containing the following robot state variables in order:
        [
            - joint positions (qpos)
            - end-effector position in robot's base frame (ee_pos_base)
            - end-effector quaternion in robot's base frame, must be normalized to represent a valid rotation (ee_quat_base)
            - target position in robot's base frame (target_pos_base)
        ]

    Hints: You can use the provided functions quat_mul, quat_conjugate, quat_normalize, rot_mat_to_quat for quaternion operations.
    """
    qpos = np.asarray(qpos, dtype=np.float64).ravel()
    base_rot = np.asarray(base_rot_w, dtype=np.float64)
    base_pos = np.asarray(base_pos_w, dtype=np.float64).ravel()

    # 位置：世界坐标差旋转到基座坐标系，使策略对基座绝对位姿不变
    ee_pos_base = base_rot.T @ (np.asarray(ee_pos_w, dtype=np.float64).ravel() - base_pos)
    target_pos_base = base_rot.T @ (np.asarray(target_pos_w, dtype=np.float64).ravel() - base_pos)

    # 姿态：q_base^{-1} * q_ee 得到末端相对基座的旋转，再归一化
    quat_base = rot_mat_to_quat(base_rot)
    quat_ee = rot_mat_to_quat(np.asarray(ee_rot_w, dtype=np.float64))
    ee_quat_base = quat_normalize(quat_mul(quat_conjugate(quat_base), quat_ee))

    return np.concatenate([qpos, ee_pos_base, ee_quat_base, target_pos_base])
