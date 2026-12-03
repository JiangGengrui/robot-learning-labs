# 微处理器与机器人 · 实验8：机器人强化学习
# 实验效果：完成动态规划、DQN、PPO 和 SAC 实验并比较结果。

"""
Hyperparameters for Exercise 2 (DQN).

You are encouraged to tune:
- lr
- epsilon
- target_update
- hidden_dim

Please keep the remaining parameters unchanged unless explicitly stated.
"""

DQN_PARAMETERS = {
    # TODO: Tune the following hyperparameters
    # Replace the default values with your own choices.
    "lr": 2e-3,            # TODO
    "epsilon": 0.01,       # TODO
    "target_update": 10,   # TODO
    "hidden_dim": 128,     # TODO
    
    # Fixed parameters
    "gamma": 0.99,
    "num_episodes": 500,
    "buffer_size": 10000,
    "minimal_size": 500,
    "batch_size": 64,
    "seed": 0,
}