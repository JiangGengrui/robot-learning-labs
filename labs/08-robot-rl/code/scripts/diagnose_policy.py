# 微处理器与机器人 · 实验8：机器人强化学习
# 逐回合诊断训练好的策略：初始/最终误差、动作饱和、关节速度与回合内误差曲线。

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from envs.so100_rl_env import SO100RLEnv
from exercises.ex3_ppo import PPOAgent
from exercises.ex3_ppo_config import PPO_PARAMETERS
from exercises.ex4_sac import SACAgent
from exercises.ex4_sac_config import SAC_PARAMETERS
from rl.common import set_seed


def build_agent(algo, env, device):
    if algo == "ppo":
        config = PPO_PARAMETERS
        agent = PPOAgent(
            obs_dim=env.state_dim,
            act_dim=env.action_dim,
            hidden_sizes=config["hidden_sizes"],
            n_steps=config["n_steps"],
            mini_batch_size=config["mini_batch_size"],
            n_epochs=config["n_epochs"],
            gamma=config["gamma"],
            gae_lambda=config["gae_lambda"],
            surrogate_loss_coeff=config["surrogate_loss_coeff"],
            value_loss_coeff=config["value_loss_coeff"],
            entropy_coeff=config["entropy_coeff"],
            clip_ratio=config["clip_ratio"],
            learning_rate=config["learning_rate"],
            target_kl=config["target_kl"],
            max_grad_norm=config["max_grad_norm"],
            device=device,
        )
    else:
        config = SAC_PARAMETERS
        agent = SACAgent(
            obs_dim=env.state_dim,
            act_dim=env.action_dim,
            hidden_sizes=config["hidden_sizes"],
            actor_lr=config["actor_lr"],
            critic_lr=config["critic_lr"],
            alpha_lr=config["alpha_lr"],
            gamma=config["gamma"],
            tau=config["tau"],
            init_alpha=config["init_alpha"],
            target_entropy=config["target_entropy"],
            device=device,
        )
    return agent


def main():
    parser = argparse.ArgumentParser(description="诊断训练好的 PPO/SAC 策略。")
    parser.add_argument("--algo", choices=["ppo", "sac"], required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--num_episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")
    xml_path = (ROOT_DIR / "assets" / "mujoco" / "so100_pos_ctrl.xml").resolve()
    env = SO100RLEnv(xml_path=xml_path, render_mode=None)
    env.reset(seed=args.seed)

    agent = build_agent(args.algo, env, device)
    agent.load(args.model_path)
    agent.eval_mode()

    episodes = []
    with torch.inference_mode():
        for _ in range(args.num_episodes):
            obs, _ = env.reset()
            target = env.data.mocap_pos[0].copy()
            base = env.data.body("Base").xpos.copy()
            ee_pos = env.data.site("ee_site").xpos.copy()
            initial_error = float(np.linalg.norm(ee_pos - target))

            errors, sat_flags, qvel_max = [], [], []
            done = False
            while not done:
                obs_tensor = torch.as_tensor(
                    obs, dtype=torch.float, device=device
                ).unsqueeze(0)
                action = agent.predict_action(obs_tensor).cpu().numpy().squeeze(0)
                obs, reward, terminated, truncated, info = env.step(action)
                errors.append(float(info["ee_tracking_error"]))
                sat_flags.append(float(np.mean(np.abs(action) >= 0.999)))
                qvel_max.append(float(np.max(np.abs(env.data.qvel.flat[:]))))
                done = terminated or truncated

            episodes.append(
                {
                    "initial_error": initial_error,
                    "final_error": errors[-1],
                    "mean_error": float(np.mean(errors)),
                    "min_error": float(np.min(errors)),
                    "target_distance": float(np.linalg.norm(target - base)),
                    "saturation_fraction": float(np.mean(sat_flags)),
                    "max_joint_speed": float(np.max(qvel_max)),
                    "errors": errors,
                }
            )

    env.close()

    initial = np.array([e["initial_error"] for e in episodes])
    final = np.array([e["final_error"] for e in episodes])
    mean_err = np.array([e["mean_error"] for e in episodes])
    saturation = np.array([e["saturation_fraction"] for e in episodes])
    target_distance = np.array([e["target_distance"] for e in episodes])
    error_curve = np.array([e["errors"] for e in episodes])

    summary = {
        "algo": args.algo,
        "model_path": args.model_path,
        "num_episodes": len(episodes),
        "initial_error_mean": float(initial.mean()),
        "final_error_mean": float(final.mean()),
        "mean_error_mean": float(mean_err.mean()),
        "mean_error_std": float(mean_err.std()),
        "final_error_min": float(final.min()),
        "final_error_max": float(final.max()),
        "error_reduction_fraction": float(
            np.mean((initial - final) / np.maximum(initial, 1e-8))
        ),
        "improved_episode_fraction": float(np.mean(final < initial)),
        "saturation_fraction_mean": float(saturation.mean()),
        "target_distance_mean": float(target_distance.mean()),
        "error_curve_mean": error_curve.mean(axis=0).tolist(),
        "error_curve_std": error_curve.std(axis=0).tolist(),
        "episodes": episodes,
    }

    out = Path(args.out) if args.out else (
        ROOT_DIR / "logs" / "diagnose" / f"{args.algo}_seed{args.seed}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"[{args.algo}] initial={summary['initial_error_mean']:.4f} m "
        f"final={summary['final_error_mean']:.4f} m "
        f"mean={summary['mean_error_mean']:.4f} m "
        f"reduction={summary['error_reduction_fraction'] * 100:.1f}% "
        f"improved={summary['improved_episode_fraction'] * 100:.1f}% "
        f"saturation={summary['saturation_fraction_mean'] * 100:.1f}% "
        f"target_distance={summary['target_distance_mean']:.3f} m"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
