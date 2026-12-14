"""
Phase 2 (ส่วนที่ 1): วัดความแม่นยำของการหาตำแหน่งวัตถุจากกล้อง RGB-D

วิธีใช้:
    python scripts/phase2_perception.py --episodes 200
"""
import argparse
from pathlib import Path

import cv2
import gymnasium as gym
import gymnasium_robotics
import imageio.v2 as imageio
import numpy as np

from grasping.perception import CubeDetector, RGBDCamera, world_to_pixels
from grasping.perception.detector import paint_object

gym.register_envs(gymnasium_robotics)

MEDIA_DIR = Path(__file__).resolve().parents[1] / "media"


def annotate(rgb, det, cam):
    img = rgb.copy()
    cv2.drawContours(img, [det.contour], -1, (255, 220, 0), 1)
    u, v, _ = world_to_pixels(det.position, cam)
    center = (round(float(u[0])), round(float(v[0])))
    cv2.drawMarker(img, center, (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
    text = "xyz = " + ", ".join(f"{c:.3f}" for c in det.position) + " m"
    cv2.putText(img, text, (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = gym.make("FetchPickAndPlace-v4")
    sim = env.unwrapped
    paint_object(sim.model)
    camera = RGBDCamera(sim.model, sim.data)
    detector = CubeDetector()

    errors, occluded_errors, missed, saved = [], [], 0, False
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        rgb, depth = camera.capture()
        det = detector.detect(rgb, depth, camera.params)
        if det is None:
            missed += 1
            continue
        # ตำแหน่งจริงจาก simulator ใช้วัดผลเท่านั้น ไม่ได้ส่งให้ detector
        error = np.linalg.norm(det.position - sim.data.body("object0").xpos) * 1000
        (occluded_errors if det.occluded else errors).append(error)
        if not det.occluded and not saved:
            imageio.imwrite(MEDIA_DIR / "phase2_detection.png", annotate(rgb, det, camera.params))
            saved = True
    camera.close()
    env.close()

    n = args.episodes
    print(f"Fully visible : {len(errors)}/{n}")
    if errors:
        print(f"  error mean {np.mean(errors):.2f} mm | p95 {np.percentile(errors, 95):.2f} mm"
              f" | max {np.max(errors):.2f} mm")
    print(f"Flagged occluded : {len(occluded_errors)}/{n}")
    if occluded_errors:
        print(f"  error mean {np.mean(occluded_errors):.2f} mm | max {np.max(occluded_errors):.2f} mm")
    print(f"Not detected : {missed}/{n}")


if __name__ == "__main__":
    main()
