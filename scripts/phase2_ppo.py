"""
Phase 2: PPO baseline บน FetchPickAndPlace เพื่อเทียบกับ SAC + HER

PPO ใช้ HER ไม่ได้ (on-policy) จึงใช้ dense reward แบบเดียวกับ Phase 1
ส่วนการช่วยเริ่มแบบจับวัตถุไว้แล้ว และวิธีวัดผล เหมือนกับ SAC + HER ทุกอย่าง

วิธีใช้:
    python scripts/phase2_ppo.py --mode train --timesteps 5000000
    python scripts/phase2_ppo.py --mode eval
"""
import argparse

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from phase2_grasp import ROOT, make_env, run_episodes


class SaveStats(BaseCallback):
    """บันทึกค่า normalize คู่กับ best model ให้ตรงช่วงเวลาเดียวกัน"""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        self.training_env.save(str(self.path))
        return True


def train(args):
    out_dir = ROOT / "models" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    env = make_vec_env(make_env, n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(grasped_prob=args.grasped_prob, reward_type="dense"))
    env = VecNormalize(env, clip_obs=10.0, gamma=0.98)
    eval_env = make_vec_env(make_env, n_envs=1, seed=args.seed + 10_000, vec_env_cls=DummyVecEnv,
                            env_kwargs=dict(reward_type="dense"))
    eval_env = VecNormalize(eval_env, norm_reward=False, training=False)  # EvalCallback sync ค่าให้

    model = PPO(
        "MultiInputPolicy", env,
        learning_rate=3e-4, n_steps=512, batch_size=256, n_epochs=10,
        gamma=0.98, gae_lambda=0.95,
        policy_kwargs=dict(net_arch=[256, 256, 256]),
        tensorboard_log=str(ROOT / "logs"), device="cpu", seed=args.seed, verbose=1,
    )
    model.learn(
        args.timesteps,
        callback=EvalCallback(
            eval_env,
            callback_on_new_best=SaveStats(out_dir / "vecnormalize.pkl"),
            best_model_save_path=str(out_dir), log_path=str(out_dir),
            eval_freq=max(args.eval_every // args.n_envs, 1), n_eval_episodes=50,
        ),
        log_interval=10, tb_log_name=args.run_name,
    )
    print(f"[OK] {model.num_timesteps} steps, บันทึกที่ {out_dir}")
    env.close()
    eval_env.close()


def evaluate(args):
    out_dir = ROOT / "models" / args.run_name
    stats = VecNormalize.load(str(out_dir / "vecnormalize.pkl"), DummyVecEnv([make_env]))
    model = PPO.load(out_dir / "best_model", device="cpu")
    run_episodes(lambda obs: model.predict(stats.normalize_obs(obs), deterministic=True)[0], args)
    stats.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval"], required=True)
    p.add_argument("--run-name", default="ppo_seed0")
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--grasped-prob", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.set_defaults(gif_episodes=0)
    return p.parse_args()


if __name__ == "__main__":  # จำเป็นบน Windows เพราะใช้ multiprocessing
    args = parse_args()
    train(args) if args.mode == "train" else evaluate(args)
