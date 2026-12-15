"""
Phase 2 (ส่วนที่ 2): Pick-and-place ด้วย SAC + HER บน FetchPickAndPlace (sparse reward)

วิธีใช้:
    python scripts/phase2_grasp.py --mode train --timesteps 1000000
    python scripts/phase2_grasp.py --mode train --resume       # เทรนต่อจาก checkpoint ให้ครบ --timesteps
    python scripts/phase2_grasp.py --mode eval                 # วัดผล best model + GIF
    python scripts/phase2_grasp.py --mode train --camera --run-name sac_her_camera_seed0
    python scripts/phase2_grasp.py --mode eval --camera --run-name sac_her_camera_seed0
"""
import argparse
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import MultiInputPolicy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

ROOT = Path(__file__).resolve().parents[1]
ENV_ID = "FetchPickAndPlace-v4"
TABLE_HEIGHT = 0.425  # ความสูงของศูนย์กลางลูกบาศก์เมื่อวางบนโต๊ะ (เมตร)


class StartGrasped(gym.Wrapper):
    """เริ่มบาง episode โดยมีวัตถุอยู่ใน gripper แล้ว (ใช้ตอนเทรนเท่านั้น)

    การสำรวจแบบสุ่มแทบไม่เคยแตะวัตถุ HER จึงไม่มีอะไรให้เรียน
    วิธีนี้มาจาก Andrychowicz et al. 2017 (Hindsight Experience Replay)
    """

    def __init__(self, env, prob: float):
        super().__init__(env)
        self.prob = prob

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.unwrapped.np_random.random() < self.prob:
            obs = self._grasp(obs)
        return obs, info

    def _grasp(self, obs):
        # step ที่ unwrapped: ไม่นับรวมใน TimeLimit และไม่เข้า replay buffer
        # (ความสูงเหนือวัตถุ, คำสั่ง gripper: 1=เปิด -1=ปิด, จำนวน step)
        for height, gripper, steps in [(0.10, 1, 10), (0.0, 1, 8), (0.0, -1, 5)]:
            for _ in range(steps):
                target = obs["achieved_goal"] + [0, 0, height]
                move = np.clip((target - obs["observation"][:3]) / 0.05, -1, 1)
                obs = self.unwrapped.step(np.append(move, gripper).astype(np.float32))[0]
        return obs


class ExploringSAC(SAC):
    """SAC ที่สุ่ม action ล้วนเป็นบางครั้ง เพราะ entropy ของ SAC หดเร็วเกินไปใน sparse reward"""

    random_action_prob = 0.0

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        action, buffer_action = super()._sample_action(learning_starts, action_noise, n_envs)
        explore = np.random.random(n_envs) < self.random_action_prob
        if explore.any():
            action, buffer_action = action.copy(), buffer_action.copy()
            action[explore] = [self.action_space.sample() for _ in range(explore.sum())]
            buffer_action[explore] = self.policy.scale_action(action[explore])
        return action, buffer_action


class ActorInput(BaseFeaturesExtractor):
    """input ของ actor: observation + desired_goal โดยไม่มี achieved_goal

    เมื่อใช้กล้อง achieved_goal คือตำแหน่งจริงจาก simulator (ไว้ให้ HER คิด reward)
    actor จึงต้องไม่เห็น ส่วน critic ใช้ตอนเทรนเท่านั้น จึงเห็นค่าจริงได้ (asymmetric actor-critic)
    """

    def __init__(self, observation_space):
        dim = observation_space["observation"].shape[0] + observation_space["desired_goal"].shape[0]
        super().__init__(observation_space, features_dim=dim)

    def forward(self, obs):
        return torch.cat([obs["observation"], obs["desired_goal"]], dim=1)


class CameraActorPolicy(MultiInputPolicy):
    def make_actor(self, features_extractor=None):
        return super().make_actor(ActorInput(self.observation_space))


def make_env(render_mode=None, grasped_prob=0.0, reward_type="sparse", camera=False):
    # ลงทะเบียนในนี้ เพราะ process ย่อยของ SubprocVecEnv บน Windows เริ่มจากศูนย์
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID, reward_type=reward_type, render_mode=render_mode)
    if grasped_prob > 0:
        env = StartGrasped(env, grasped_prob)
    if camera:
        from grasping.envs.camera_obs import CameraCubeObservation
        env = CameraCubeObservation(env)
    return env


class CheckpointWithBuffer(BaseCallback):
    """บันทึกโมเดลและ replay buffer ทับไฟล์เดิม เพื่อให้เทรนต่อได้ถ้าเครื่องดับกลางทาง"""

    def __init__(self, out_dir: Path, every: int):
        super().__init__()
        self.out_dir, self.every, self.last = out_dir, every, 0

    def _on_training_start(self):
        self.last = self.num_timesteps

    def _on_step(self):
        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            save_checkpoint(self.model, self.out_dir)
        return True


def save_checkpoint(model, out_dir: Path):
    # เขียนไฟล์ชั่วคราวก่อนแล้วค่อยสลับ ไฟล์เดิมจึงไม่เสียถ้าถูกขัดจังหวะระหว่างเขียน
    model.save(out_dir / "last.tmp.zip")
    model.save_replay_buffer(out_dir / "buffer.tmp.pkl")
    (out_dir / "last.tmp.zip").replace(out_dir / "last.zip")
    (out_dir / "buffer.tmp.pkl").replace(out_dir / "buffer.pkl")


def train(args):
    out_dir = ROOT / "models" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "last.zip").exists() and not args.resume:
        raise SystemExit(f"{out_dir} มี checkpoint อยู่แล้ว: ใช้ --resume หรือเปลี่ยน --run-name")
    torch.set_num_threads(args.threads)

    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    env = make_vec_env(make_env, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls,
                       env_kwargs=dict(grasped_prob=args.grasped_prob, camera=args.camera))
    # eval เริ่มแบบปกติเสมอ ไม่มีการช่วยจับ
    eval_env = make_vec_env(make_env, n_envs=1, seed=args.seed + 10_000,
                            env_kwargs=dict(camera=args.camera))

    if args.resume:
        model = ExploringSAC.load(out_dir / "last", env=env, device=args.device)
        model.load_replay_buffer(out_dir / "buffer.pkl")
        # learn() บวกจำนวน step ที่ทำไปแล้วเข้าไปเอง จึงส่งเฉพาะส่วนที่เหลือ
        remaining = args.timesteps - model.num_timesteps
        print(f"Resume ที่ {model.num_timesteps} steps")
    else:
        model = ExploringSAC(
            CameraActorPolicy if args.camera else "MultiInputPolicy",
            env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
            learning_rate=1e-3,
            buffer_size=1_000_000,
            learning_starts=max(1_000, 100 * args.n_envs),  # HER ต้องมี episode ที่จบแล้วก่อน
            batch_size=args.batch_size,
            gamma=args.gamma,
            tau=args.tau,
            train_freq=1,
            gradient_steps=args.gradient_steps,
            policy_kwargs=dict(net_arch=[256, 256, 256]),
            tensorboard_log=str(ROOT / "logs"),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )
        model.random_action_prob = args.random_action_prob
        remaining = args.timesteps

    if remaining > 0:
        callbacks = [
            EvalCallback(
                eval_env,
                best_model_save_path=str(out_dir),
                log_path=str(out_dir),
                eval_freq=max(args.eval_every // args.n_envs, 1),
                n_eval_episodes=50,
                deterministic=True,
            ),
            CheckpointWithBuffer(out_dir, args.checkpoint_every),
        ]
        model.learn(
            remaining,
            callback=callbacks,
            log_interval=40,
            tb_log_name=args.run_name,
            reset_num_timesteps=not args.resume,
        )
        save_checkpoint(model, out_dir)
    env.close()
    eval_env.close()
    print(f"[OK] {model.num_timesteps} steps, บันทึกที่ {out_dir}")


def evaluate(args):
    """วัด success rate แยกเป้าหมายบนโต๊ะกับกลางอากาศ

    เป้าหมายบนโต๊ะทำสำเร็จได้ด้วยการดันโดยไม่ต้องหยิบ
    เฉพาะเป้าหมายกลางอากาศจึงพิสูจน์ว่า policy หยิบวัตถุได้จริง
    """
    model = ExploringSAC.load(ROOT / "models" / args.run_name / "best_model", device="cpu",
                              custom_objects=dict(replay_buffer_class=None, replay_buffer_kwargs={}))
    run_episodes(lambda obs: model.predict(obs, deterministic=True)[0], args)


def run_episodes(policy, args):
    env = make_env(render_mode="rgb_array", camera=getattr(args, "camera", False))
    results, frames, recorded = [], [], 0
    for ep in range(args.eval_episodes):
        obs, _ = env.reset(seed=1_000_000 + args.seed + ep)  # ไม่ซ้ำกับ seed ตอนเทรน
        height = obs["desired_goal"][2] - TABLE_HEIGHT
        record = height > 0.05 and recorded < args.gif_episodes  # GIF แสดงเฉพาะเป้าหมายที่ต้องยก
        recorded += record
        truncated = False
        while not truncated:
            obs, _, _, truncated, info = env.step(policy(obs))
            if record:
                frames.append(env.render())
        error = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
        results.append((height, info["is_success"], error))
    env.close()

    height, success, error = np.array(results, dtype=float).T
    # เกณฑ์สำเร็จคือ 5 ซม. จึงนับเฉพาะเป้าหมายที่สูงกว่านั้นว่าต้องยก
    for name, sel in [("All", height > -1), ("Must lift (> 5 cm)", height > 0.05),
                      ("No lift needed", height <= 0.05)]:
        if sel.any():
            print(f"{name:20s} success {success[sel].mean() * 100:5.1f}%"
                  f"  ({int(success[sel].sum())}/{sel.sum()})"
                  f"  final error median {np.median(error[sel]) * 1000:.1f} mm")
    if frames:
        name = "phase2_camera_grasp_demo.gif" if getattr(args, "camera", False) else "phase2_grasp_demo.gif"
        path = ROOT / "media" / name
        imageio.mimsave(path, frames[::2], duration=0.08, loop=0)
        print(f"[OK] {path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval"], required=True)
    p.add_argument("--run-name", default="sac_her_seed0")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--camera", action="store_true",
                   help="ให้ actor เห็นตำแหน่งวัตถุจากกล้องแทนค่าจริง (ช้ากว่าเพราะต้องเรนเดอร์ทุก step)")
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--gradient-steps", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--grasped-prob", type=float, default=0.5)
    p.add_argument("--random-action-prob", type=float, default=0.2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--checkpoint-every", type=int, default=100_000)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--gif-episodes", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":  # จำเป็นบน Windows เพราะใช้ multiprocessing
    args = parse_args()
    train(args) if args.mode == "train" else evaluate(args)
