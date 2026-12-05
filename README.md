# Robotic Grasping in Physics Simulation

A modular robot-learning project built on **MuJoCo**, **Gymnasium-Robotics** and **Stable-Baselines3 (PPO)**.
The goal is to progress from closed-loop reaching to vision-based grasping with sim-to-real-oriented training.

| Phase | Topic | Status |
|---|---|---|
| 1 | Baseline reaching with PPO (FetchReach) | Done |
| 2 | RGB-D perception (OpenCV) + pick-and-place | Planned |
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
| Final-distance metric | TODO: re-measure after fixing the evaluation bug |

**Limitations**
- Reaching is an easy task for PPO with dense reward; results are from one seed only.
- The policy reads the goal directly from the simulator (no perception yet).
- Multi-seed runs (mean +/- std) are planned.

## Roadmap

**Phase 2: Perception and grasping**
- Simulated RGB-D camera in MuJoCo
- OpenCV object detection (HSV threshold + contours)
- Pixel + depth to 3D world coordinates (target error < 1 cm, unit-tested)
- FetchPickAndPlace; PPO baseline vs SAC + HER

**Phase 3: Domain randomization**
- Gymnasium wrappers randomizing object mass, friction, color, lighting
- Observation and depth noise
- Compare policies trained with and without DR on out-of-distribution parameters

## Repository layout

```
robotic-grasping-sim/
├── configs/
├── src/grasping/{envs,perception,agents,utils}/
├── scripts/            # phase1_reach.py, phase2_grasp.py, phase3_domain_rand.py
├── models/  logs/  media/
└── tests/
```
