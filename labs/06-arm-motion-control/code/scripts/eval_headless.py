# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 实验效果：无窗口评估机械臂目标跟踪策略，并报告误差与到达率。
import argparse
import sys
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from env.so100_tracking_env import SO100TrackEnv

def main():
    p=argparse.ArgumentParser(description='在独立目标上评估机械臂策略')
    p.add_argument('--model',type=Path,required=True);p.add_argument('--episodes',type=int,default=30);p.add_argument('--seed',type=int,default=9001);p.add_argument('--threshold',type=float,default=.03)
    a=p.parse_args()
    if a.episodes<1 or a.threshold<=0:p.error('episodes 和 threshold 必须为正')
    model=PPO.load(str(a.model),device='cpu');env=SO100TrackEnv(ROOT/'so101_gym/assets/so100_pos_ctrl.xml',render_mode=None)
    # reset_robot / reset_target_position 用的是 numpy 全局随机数，env.reset(seed=...) 管不到它；
    # 而 PPO.load 会把全局状态重置成固定值（实测不同 --seed 结果完全相同），
    # 因此必须在建好模型、首次 env.reset 之前显式播种。
    np.random.seed(a.seed)
    means=[];ends=[]
    try:
        for i in range(a.episodes):
            obs,_=env.reset(seed=a.seed if i==0 else None);errors=[]
            while True:
                action,_=model.predict(obs,deterministic=True);obs,_,terminated,truncated,info=env.step(action);errors.append(float(info['ee_tracking_error']))
                if terminated or truncated:break
            means.append(float(np.mean(errors)));ends.append(errors[-1]);print(f'回合 {i+1}: 平均误差 {means[-1]:.4f} m，最终误差 {ends[-1]:.4f} m')
    finally:env.close()
    print(f'平均跟踪误差 {np.mean(means):.4f} m；最终误差不大于 {a.threshold:.3f} m 的比例 {np.mean(np.asarray(ends)<=a.threshold):.1%}（{a.episodes} 回合）')
if __name__=='__main__':main()
