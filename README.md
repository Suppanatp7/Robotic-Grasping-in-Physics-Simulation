# Robotic Grasping in Physics Simulation

A modular robot-learning project built on **MuJoCo**, **Gymnasium-Robotics** and **Stable-Baselines3 (PPO, SAC + HER)**.
The goal is to progress from closed-loop reaching to vision-based grasping with sim-to-real-oriented training.

| Phase | Topic | Status |
|---|---|---|
| 1 | Baseline reaching with PPO (FetchReach) | Done |
| 2 | RGB-D perception (OpenCV) + pick-and-place | Done: grasping from the camera at 97-98.5% |
| 3 | Domain randomization (mass, friction, color, light, sensor noise) | Planned |

![Phase 1 demo](media/phase1_reach_demo.gif)

## Tech stack

- Python 3.10 (Conda), Windows laptop, CPU only (no external hardware)
- MuJoCo >= 3.1, Gymnasium, Gymnasium-Robotics
- Stable-Baselines3 (PPO, SAC + HER), PyTorch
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

## Phase 2: Pick-and-Place with SAC + HER

```bash
python scripts/phase2_grasp.py --mode train --seed 0 --run-name sac_her_seed0   # 1M steps
python scripts/phase2_grasp.py --mode train --resume                            # continue after an interruption
python scripts/phase2_grasp.py --mode eval --run-name sac_her_seed0
```

![Pick-and-place demo](media/phase2_grasp_demo.gif)

**Results** (best checkpoint of each seed, 200 deterministic episodes, success = within 5 cm at the last step)

| Goals | Seed 0 | Seed 1 |
|---|---|---|
| All | 200/200 | 200/200 |
| Must lift the cube (> 5 cm) | 79/79 | 79/79 |
| Median final error, all goals | 20.0 mm | 13.8 mm |

Training took about 5.1 hours on a laptop CPU with both seeds running at once.
Lifting goals are reported separately because goals near the table can be reached by pushing.

**What made it work**

| Training setup | Steps | All goals | Must lift |
|---|---|---|---|
| SAC + HER only | 300k | 4.0% | 0/79 |
| + grasped starts and random actions | 200k | 87.5% | 63/79 |

- Without help, the cube moved in only about 5% of training episodes, so HER had almost nothing to relabel.
- Half of the **training** episodes start with the cube already grasped by a short script
  (as in Andrychowicz et al., 2017), and 20% of training actions are random.
- **Evaluation always uses the standard start**, with no assistance.
- The two changes were added together, so their separate effects were not measured.

**Comparison with PPO** (`scripts/phase2_ppo.py`, 200 episodes, unassisted starts)

| Method | Training steps | All goals | Must lift |
|---|---|---|---|
| Do nothing (zero action) | - | 4.0% | 0/79 |
| PPO, dense reward, seed 0 | 5M | 4.0% | 0/79 |
| PPO, dense reward, seed 1 | 5M | 4.0% | 0/79 |
| SAC + HER, seeds 0 and 1 | 1M | 100% | 79/79 |

- PPO cannot use HER, so it gets the dense reward (`-distance` from cube to goal), plus the same grasped
  starts, random seeds and evaluation. Each PPO run took about 1.4 hours (about 1,000 steps/s).
- PPO scored the same as doing nothing: in 8 of the 200 episodes the goal is already within 5 cm of the cube.
- Its training reward still improved (about -13.5 to -8), probably from the grasped starts alone.
  The dense reward gives no signal for moving the gripper to the cube, so PPO never learned to grasp.
- PPO was not tuned, so this shows that this setup fails, not that PPO cannot learn the task.

**Grasping from the camera** (`scripts/phase2_camera_grasp.py`, same trained policy, no retraining, 200 episodes)

The cube's position, velocity and rotation in the policy's input are replaced with camera-based estimates.
The camera measures only position, so velocity comes from the change between steps and rotation is set to zero.

| What the policy sees | Seed 0 all | Seed 0 must lift | Seed 1 all | Seed 1 must lift |
|---|---|---|---|---|
| True cube state (as in training) | 100% | 79/79 | 100% | 79/79 |
| True position only (velocity from differences, no rotation) | 99.5% | 78/79 | 100% | 79/79 |
| Camera once at the start, then follow the gripper while gripped | 77.5% | 66/79 | 69.0% | 61/79 |
| Camera every step, ignoring partly hidden views | 44.5% | 39/79 | 54.5% | 49/79 |
| Camera every step, including partly hidden views | 1.0% | 1/79 | 6.0% | 0/79 |

- Velocity and rotation are not the problem: the true position alone keeps 99.5-100%.
- The policy does not grip the cube cleanly. It nudges, tips and scoops it, often moving it several
  centimeters before a stable grip, so a position seen once can go stale.
- During that contact the gripper hides part of the cube, and the camera estimate is off by about 2-3 cm.
  The policy was trained on exact positions and does not tolerate that, so looking more often makes it worse.
- "Gripped" is detected from the sum of the two finger widths, which a real robot measures with encoders.
  The policy often grips off-center, so the width of each finger alone is unreliable.

**Retraining with the camera in the loop**

```bash
python scripts/phase2_grasp.py --mode train --camera --timesteps 600000 --seed 0 --run-name sac_her_camera_seed0
python scripts/phase2_grasp.py --mode eval --camera --run-name sac_her_camera_seed0
```

![Camera-driven pick-and-place](media/phase2_camera_grasp_demo.gif)

The policy is trained from scratch with the camera every step (partly hidden views ignored, following the
gripper while gripped), so it learns to work with the camera's errors instead of exact positions.
Only the actor sees camera estimates. The critic and HER still use the true cube position, which
is used only during training (asymmetric actor-critic). Same 200 evaluation episodes, unassisted starts:

| Policy | Seed 0 all | Seed 0 must lift | Seed 1 all | Seed 1 must lift |
|---|---|---|---|---|
| Trained on true state, camera added afterwards (best mode above) | 77.5% | 66/79 | 69.0% | 61/79 |
| **Trained with the camera** (600k steps) | **97.0%** | **77/79** | **98.5%** | **77/79** |

- Median final error: 22.7 mm (seed 0) and 23.7 mm (seed 1), against 20.0 and 13.8 mm with the true state.
- The same camera mode that scored 44.5-54.5% with the old policy now scores 97-98.5%.
- Training took about 11 hours for both seeds at once, because the camera renders an image every step.
  Part of that was a slowdown while the screen was off; the first 300k steps took about 2.7 hours.

**Limitations**
- With the camera, success is 97-98.5% instead of 100%, and the cube ends up a few millimetres farther from the goal.
- Two seeds, one cube size, and no physics or sensor variation.

## Roadmap

**Phase 3: Domain randomization** (not started)
- Gymnasium wrappers randomizing object mass, friction, color, lighting
- Observation and depth noise
- Compare policies trained with and without DR on out-of-distribution parameters

## Repository layout

```
robotic-grasping-sim/
├── src/grasping/perception/   # RGB-D camera, cube detector
├── src/grasping/envs/         # camera-based cube state for the policy
├── scripts/                   # phase1_reach.py, phase2_*.py
├── tests/
├── envs/                      # placeholder for Phase 3 wrappers
└── models/  logs/  media/
```
