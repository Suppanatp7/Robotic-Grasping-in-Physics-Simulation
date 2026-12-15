"""
Phase 2 (ส่วนที่ 3): ให้ policy SAC + HER หยิบวัตถุโดยใช้ตำแหน่งจากกล้องแทนค่าจริงจาก simulator

วิธีใช้:
    python scripts/phase2_camera_grasp.py                  # เทียบทุกแบบ 200 episode
    python scripts/phase2_camera_grasp.py --episodes 50 --run-name sac_her_seed1

แบบที่เทียบ (policy ตัวเดียวกัน ไม่ได้เทรนใหม่):
    sim             ตำแหน่ง ความเร็ว การหมุนจริงจาก simulator (เหมือนตอนเทรน)
    sim-position    ตำแหน่งจริง แต่ความเร็วคำนวณจากผลต่าง และไม่มีข้อมูลการหมุน
    camera-once     กล้องดูครั้งเดียวตอนเริ่ม จากนั้นใช้กฎ "หนีบอยู่ = เคลื่อนตาม gripper"
    camera          กล้องทุก step และใช้กฎเดียวกันเมื่อกล้องเห็นไม่ครบ
    camera-all      กล้องทุก step รวมภาพที่ถูกบังบางส่วนด้วย
"""
import argparse

import numpy as np
from stable_baselines3 import HerReplayBuffer  # noqa: F401  (ให้ pickle ของโมเดลโหลดได้)

from grasping.envs import CubeTracker, replace_cube_state
from grasping.envs.camera_obs import FINGERS, GRIP
from grasping.perception import CubeDetector, RGBDCamera
from grasping.perception.detector import paint_object
from phase2_grasp import ROOT, TABLE_HEIGHT, ExploringSAC, make_env

MODES = ["sim", "sim-position", "camera-once", "camera", "camera-all"]


def run(mode, model, args):
    env = make_env()
    sim = env.unwrapped
    paint_object(sim.model)
    camera, detector = RGBDCamera(sim.model, sim.data), CubeDetector()
    tracker = CubeTracker(every_step=mode in ("camera", "camera-all"),
                          trust_occluded=(mode == "camera-all"))

    rows = []
    for ep in range(args.episodes):
        true_obs, _ = env.reset(seed=1_000_000 + ep)  # seed ชุดเดียวกับ phase2_grasp --mode eval
        height = true_obs["desired_goal"][2] - TABLE_HEIGHT
        errors, prev, truncated = [], None, False
        while not truncated:
            o = true_obs["observation"]
            if mode == "sim":
                obs = true_obs
            else:
                if mode == "sim-position":
                    position = o[3:6].copy()
                else:
                    det = detector.detect(*camera.capture(), camera.params)
                    position = (tracker.reset(det, o[GRIP]) if prev is None
                                else tracker.update(det, o[GRIP], o[FINGERS]))
                obs = replace_cube_state(true_obs, position, position if prev is None else prev)
                prev = position
                errors.append(np.linalg.norm(position - o[3:6]))
            action = model.predict(obs, deterministic=True)[0]
            true_obs, _, _, truncated, info = env.step(action)
        rows.append((height, info["is_success"], np.mean(errors) if errors else 0.0,
                     np.max(errors) if errors else 0.0,
                     tracker.used_camera / 50 if mode.startswith("camera") else 0.0))
    camera.close()
    env.close()
    return np.array(rows, dtype=float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="sac_her_seed0")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = p.parse_args()

    model = ExploringSAC.load(ROOT / "models" / args.run_name / "best_model", device="cpu",
                              custom_objects=dict(replay_buffer_class=None, replay_buffer_kwargs={}))
    print(f"{'mode':14s} {'all':>9s} {'must lift':>10s} {'pos err mean':>13s} {'p95 of max':>11s} {'camera used':>12s}")
    for mode in args.modes:
        h, ok, err, err_max, used = run(mode, model, args).T
        lift = h > 0.05
        print(f"{mode:14s} {ok.mean() * 100:8.1f}% {int(ok[lift].sum()):>4d}/{lift.sum():<5d}"
              f" {err.mean() * 1000:10.1f} mm {np.percentile(err_max, 95) * 1000:8.1f} mm"
              f" {used.mean() * 100:10.0f}%", flush=True)


if __name__ == "__main__":
    main()
