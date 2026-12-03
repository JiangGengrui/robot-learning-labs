# 微处理器与机器人 · 实验8：机器人强化学习
# 实验效果：完成动态规划、DQN、PPO 和 SAC 实验并比较结果。

SAC_PARAMETERS = {
    "seed": 42,
    "hidden_sizes": [256, 128, 128],
    "total_iterations": 205, # number of SAC update batches (not env steps)
    "learning_start_steps": 1000, # number of env steps to collect before training
    "train_freq": 1000, # number of env steps between SAC updates
    "gradient_steps": 64, # number of gradient updates per SAC update
    "batch_size": 512, # batch size for SAC update
    "eval_freq": 4096, # number of env steps between evaluations
    "replay_size": 1_000_000,
    "gamma": 0.99,
    "tau": 0.005,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "alpha_lr": 3e-4,
    "init_alpha": 0.2,
    "target_entropy": None,
    "save_interval": 100,
}