# Robotic Grasping in Physics Simulation

A modular robot-learning project built on **MuJoCo**, **Gymnasium-Robotics** and **Stable-Baselines3 (PPO)**.
The goal is to progress from closed-loop reaching to vision-based grasping with sim-to-real-oriented training.

| Phase | Topic | Status |
|---|---|---|
| 1 | Baseline reaching with PPO (FetchReach) | Done |
| 2 | RGB-D perception (OpenCV) + pick-and-place | Perception done, grasping next |
| 3 | Domain randomization (mass, friction, color, light, sensor noise) | Planned |

![Phase 1 demo](media/phase1_reach_demo.gif)

## Tech stack

- Python 3.10 (Conda), Windows laptop, CPU only (no external hardware)
- MuJoCo >= 3.1, Gymnasium, Gymnasium-Robotics
- Stable-Baselines3 (PPO), PyTorch
- OpenCV, NumPy, imageio, TensorBoard

## Setup

```bash
conda env create -f environment.yml
conda activate grasp-sim
```

## Phase 1: Baseline Reaching

```bash
python scripts/phase1_reach.py --mode all          # train + eval + GIF
python scripts/phase1_reach.py --mode train --timesteps 500000
python scripts/phase1_reach.py --mode eval
tensorboard --logdir logs
```

**Setup**
- Environment: `FetchReach` (7-DOF arm + gripper) with dense reward (`-distance`)
- Agent: PPO, `MultiInputPolicy` (Dict observation), 2x256 MLP for actor and critic
- 4 parallel environments, `VecNormalize` for observations and rewards
- 500k timesteps, about 8 minutes on a laptop CPU (~1,050 fps)

**Results (single seed)**

| Metric | Value |
|---|---|
| Success rate (50 deterministic episodes) | 100% |
| Training time | ~8 min |
| Mean final distance (same 50 episodes) | 3.1 mm |

**Limitations**
- Reaching is an easy task for PPO with dense reward; results are from one seed only.
- The policy reads the goal directly from the simulator (no perception yet).
- Multi-seed runs (mean +/- std) are planned.

## Phase 2: RGB-D Perception

```bash
python scripts/phase2_perception.py --episodes 500   # accuracy benchmark + annotated image
pytest                                               # perception tests
```

![Detected cube](media/phase2_detection.png)

A simulated RGB-D camera (480x480) looks at the `FetchPickAndPlace` table. The cube is found by color
(HSV threshold + largest contour), its pixels are projected to 3D using depth and the camera pose, and
its center is computed from the visible top face. The simulator's true position is used only for scoring.

**Results (500 random cube positions, seeds 0-499)**

| Case | Episodes | Mean error | Max error |
|---|---|---|---|
| Top face fully visible | 448 (89.6%) | 0.52 mm | 1.59 mm |
| Flagged as occluded by the gripper | 52 (10.4%) | 21.3 mm | 36.9 mm |

The < 1 cm target is met whenever the cube is not flagged. Flagged positions should not be used for grasping.

**Limitations**
- The cube is recolored magenta, its size is assumed known, and it must lie flat on the table.
- Color and depth are noise-free; sensor noise is part of Phase 3.
- The detector is not connected to a policy yet.

## Roadmap

**Phase 2: Grasping (remaining)**
- FetchPickAndPlace; PPO baseline vs SAC + HER

**Phase 3: Domain randomization**
- Gymnasium wrappers randomizing object mass, friction, color, lighting
- Observation and depth noise
- Compare policies trained with and without DR on out-of-distribution parameters

## Repository layout

```
robotic-grasping-sim/
├── src/grasping/perception/   # RGB-D camera, cube detector
├── scripts/                   # phase1_reach.py, phase2_perception.py
├── tests/
├── envs/                      # placeholder for Phase 3 wrappers
└── models/  logs/  media/
```
