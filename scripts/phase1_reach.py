"""
Phase 1: Baseline Reaching ด้วย PPO บน MuJoCo (FetchReach)

วิธีใช้:
    python scripts/phase1_reach.py --mode all                  # train + eval + gif
    python scripts/phase1_reach.py --mode train --timesteps 500000
    python scripts/phase1_reach.py --mode eval                 # ใช้โมเดลที่เทรนไว้แล้ว
    tensorboard --logdir logs                                  # ดูกราฟการเรียนรู้
"""
import argparse
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

# ลงทะเบียน env ของ gymnasium-robotics (จำเป็นสำหรับ gymnasium >= 1.0)
gym.register_envs(gymnasium_robotics)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR, LOG_DIR, MEDIA_DIR = ROOT / "models", ROOT / "logs", ROOT / "media"
for d in (MODEL_DIR, LOG_DIR, MEDIA_DIR):
    d.mkdir(exist_ok=True)

# เลือกเวอร์ชัน env ตาม mujoco ที่ติดตั้ง (v4 = mujoco>=3, v3 = mujoco 2.x)
ENV_CANDIDATES = ["FetchReach-v4", "FetchReach-v3"]


def resolve_env_id() -> str:
    for env_id in ENV_CANDIDATES:
        if env_id in gym.registry:
            return env_id
    raise RuntimeError(f"ไม่พบ env ใน {ENV_CANDIDATES} กรุณาอัปเดต gymnasium-robotics")


def make_env(env_id: str, render_mode=None, seed: int = 0):
    """สร้าง env 1 ตัว (ใช้กับ make_vec_env)"""
    def _init():
        # dense reward = -distance ทำให้ PPO เรียนรู้ได้ง่ายกว่า sparse มาก
        env = gym.make(env_id, reward_type="dense", render_mode=render_mode)
        env = Monitor(env, info_keywords=("is_success",))
        env.reset(seed=seed)
        return env
    return _init


def build_train_env(env_id: str, n_envs: int, seed: int):
    # SubprocVecEnv บน Windows ต้องเรียกภายใต้ if __name__ == "__main__" (ทำไว้แล้ว)
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    venv = make_vec_env(
        lambda: make_env(env_id)(), n_envs=n_envs, seed=seed, vec_env_cls=vec_cls
    )
    # normalize obs/reward ช่วยให้ PPO เสถียรขึ้นมาก
    return VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)


def train(args):
    env_id = resolve_env_id()
    torch.set_num_threads(1)  # MLP เล็ก รันบน CPU เร็วพอ และไม่แย่ง core กับ simulator

    train_env = build_train_env(env_id, args.n_envs, args.seed)

    # eval env แยก โดยใช้ stats normalize ร่วมกับ train env
    eval_env = DummyVecEnv([make_env(env_id, seed=args.seed + 100)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    model = PPO(
        "MultiInputPolicy",              # obs เป็น Dict: observation/achieved_goal/desired_goal
        train_env,
        learning_rate=3e-4,
        n_steps=256,                     # ต่อ env -> batch รวม = 256 * n_envs
        batch_size=256,
        n_epochs=10,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        tensorboard_log=str(LOG_DIR),
        device="cpu",
        seed=args.seed,
        verbose=1,
    )

    def sync_stats(_locals, _globals):  # no-op placeholder เผื่อขยายภายหลัง
        return True

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(MODEL_DIR / "best"),
        eval_freq=max(10_000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    # ให้ eval env ใช้ running stats ล่าสุดของ train env
    class SyncCallback(EvalCallback):
        def _on_step(self):
            eval_env.obs_rms = train_env.obs_rms
            return super()._on_step()

    eval_cb.__class__ = SyncCallback

    model.learn(total_timesteps=args.timesteps, callback=eval_cb, progress_bar=False)

    model.save(MODEL_DIR / "ppo_fetchreach")
    train_env.save(str(MODEL_DIR / "vecnormalize.pkl"))
    print(f"[OK] บันทึกโมเดลที่ {MODEL_DIR}")


def evaluate(args):
    """รัน policy แบบ deterministic, วัด success rate, บันทึก GIF"""
    env_id = resolve_env_id()
    venv = DummyVecEnv([make_env(env_id, render_mode="rgb_array", seed=args.seed + 7)])
    venv = VecNormalize.load(str(MODEL_DIR / "vecnormalize.pkl"), venv)
    venv.training, venv.norm_reward = False, False  # ปิดการอัปเดต stats ตอน eval

    model = PPO.load(MODEL_DIR / "ppo_fetchreach", device="cpu")

    successes, final_dists, frames = [], [], []
    for ep in range(args.eval_episodes):
        obs, done = venv.reset(), False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = venv.step(action)
            done = bool(dones[0])
            if ep < args.gif_episodes:
                frames.append(venv.render())
        successes.append(float(infos[0].get("is_success", 0.0)))
        # VecNormalize normalize terminal_observation ด้วย จึงต้องแปลงกลับเป็นหน่วยเมตรก่อนวัดระยะ
        term = venv.unnormalize_obs(infos[0]["terminal_observation"])
        final_dists.append(
            np.linalg.norm(term["achieved_goal"] - term["desired_goal"])
        )

    print(f"Success rate : {np.mean(successes) * 100:.1f}% ({args.eval_episodes} episodes)")
    print(f"Mean final distance: {np.mean(final_dists) * 1000:.1f} mm")

    if frames:
        gif_path = MEDIA_DIR / "phase1_reach_demo.gif"
        # ลดขนาดเฟรม (ทุก 2 เฟรม) ให้ไฟล์ไม่ใหญ่เกินไปสำหรับ README
        imageio.mimsave(gif_path, frames[::2], duration=0.04, loop=0)
        print(f"[OK] บันทึก GIF ที่ {gif_path}")
    venv.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval", "all"], default="all")
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--gif-episodes", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":  # จำเป็นบน Windows เพราะใช้ multiprocessing
    args = parse_args()
    if args.mode in ("train", "all"):
        train(args)
    if args.mode in ("eval", "all"):
        evaluate(args)