# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 实验效果：在仿真中实现机械臂轨迹跟踪、PID 控制和策略控制。

import numpy as np


def generate_quintic_spline_waypoints(start, end, num_points):

    """
    TODO:

    Steps:
    1. Generate `num_points` linearly spaced time steps `s` between 0 and 1.
    2. 使用五次时间缩放公式 f(s) = 10s^3 - 15s^4 + 6s^5 计算 `f_s`。
    3. Interpolate between `start` and `end` using `start + (end - start) * f_s`.
    
    Args:
        start (np.ndarray): Starting waypoint.
        end (np.ndarray): Ending waypoint.
        num_points (int): Number of points in the trajectory.
        
    Returns:
        np.ndarray: Generated waypoints.
    """
    start = np.asarray(start, dtype=np.float64).ravel()
    end = np.asarray(end, dtype=np.float64).ravel()

    # 1. 归一化时间步 s ∈ [0, 1]
    s = np.linspace(0.0, 1.0, num_points)

    # 2. 五次时间缩放：起止速度、加速度均为零，曲线平滑无冲击
    f_s = 10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5

    # 3. 按 f_s 在起止点之间插值，返回 (num_points, dim)
    waypoints = start[None, :] + np.outer(f_s, end - start)
    return waypoints


def pid_control(tracking_error_history, timestep, Kp=150.0, Ki=0.0, Kd=0.01, integral_limit=None):
    """
    TODO:
    Compute the PID control signal based on the tracking error history.
    
    Steps:
    1. The Proportional (P) term is the most recent error.
    2. The Integral (I) term is the sum of all past errors, multiplied by the simulation timestep.
    3. The Derivative (D) term is the rate of change of the error (difference between the last two errors divided by the timestep).
       If there is only one error in history, the D term should be zero.
    4. Compute the final control signal: Kp * P + Ki * I + Kd * D.
    
    Args:
        tracking_error_history (np.ndarray): History of tracking errors.
        timestep (float): Simulation timestep.
        Kp (float): Proportional gain.
        Ki (float): Integral gain.
        Kd (float): Derivative gain.
        integral_limit (float | None): 积分项抗饱和限幅（与积分项同量纲）；None 表示不限幅。
        
    Returns:
        np.ndarray: Control signal.
    """
    history = np.atleast_2d(np.asarray(tracking_error_history, dtype=np.float64))
    if history.size == 0:
        return np.zeros(0, dtype=np.float64)

    # 1. 比例项：最近一次误差
    p_term = history[-1]

    # 2. 积分项：历史误差累加后乘以仿真步长，可选抗积分饱和限幅
    i_term = np.sum(history, axis=0) * timestep
    if integral_limit is not None:
        i_term = np.clip(i_term, -abs(integral_limit), abs(integral_limit))

    # 3. 微分项：误差变化率；历史只有一条时视为零
    if history.shape[0] > 1:
        d_term = (history[-1] - history[-2]) / timestep
    else:
        d_term = np.zeros_like(p_term)

    # 4. 汇总
    return Kp * p_term + Ki * i_term + Kd * d_term
            