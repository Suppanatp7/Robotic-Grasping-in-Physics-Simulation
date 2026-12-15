from types import SimpleNamespace

import numpy as np
import pytest

from grasping.envs import CubeTracker, replace_cube_state


def det(position, occluded=False):
    return SimpleNamespace(position=np.array(position, dtype=float), occluded=occluded)


GRIP = np.array([1.3, 0.75, 0.53])
OPEN, HOLDING = np.array([0.05, 0.05]), np.array([0.002, 0.045])  # จับเยื้องศูนย์ก็นับว่าหนีบ


def test_replace_cube_state_rewrites_only_cube_values():
    obs = {"observation": np.arange(25, dtype=float), "achieved_goal": np.zeros(3),
           "desired_goal": np.ones(3)}
    pos, prev = np.array([1.0, 2.0, 3.0]), np.array([0.9, 2.0, 3.0])
    new = replace_cube_state(obs, pos, prev)
    o = new["observation"]
    np.testing.assert_allclose(o[3:6], pos)
    np.testing.assert_allclose(o[6:9], pos - obs["observation"][0:3])
    np.testing.assert_allclose(o[14:17], pos - prev - obs["observation"][20:23])
    assert not o[11:14].any() and not o[17:20].any()
    np.testing.assert_allclose(new["achieved_goal"], pos)
    # ค่าของหุ่นยนต์เองไม่เปลี่ยน และ obs เดิมไม่ถูกแก้
    for s in (slice(0, 3), slice(9, 11), slice(20, 25)):
        np.testing.assert_allclose(o[s], obs["observation"][s])
    assert obs["observation"][3] == 3.0


def test_tracker_ignores_occluded_detection_when_not_holding():
    t = CubeTracker()
    t.reset(det([1.3, 0.75, 0.425]), GRIP)
    pos = t.update(det([1.33, 0.75, 0.44], occluded=True), GRIP, OPEN)
    np.testing.assert_allclose(pos, [1.3, 0.75, 0.425])


def test_tracker_moves_cube_with_gripper_while_holding():
    t = CubeTracker()
    t.reset(det([1.3, 0.75, 0.425]), GRIP - [0, 0, 0.1])
    moved = GRIP - [0, 0, 0.1] + [0.05, 0.0, 0.2]
    pos = t.update(None, moved, HOLDING)
    np.testing.assert_allclose(pos, [1.35, 0.75, 0.625])


def test_tracker_does_not_attach_when_gripper_is_far_away():
    t = CubeTracker()
    t.reset(det([1.3, 0.75, 0.425]), GRIP + [0.3, 0, 0])
    pos = t.update(None, GRIP + [0.4, 0, 0], HOLDING)
    np.testing.assert_allclose(pos, [1.3, 0.75, 0.425])


def test_camera_once_ignores_later_detections():
    t = CubeTracker(every_step=False)
    t.reset(det([1.3, 0.75, 0.425]), GRIP)
    np.testing.assert_allclose(t.update(det([1.2, 0.7, 0.425]), GRIP, OPEN), [1.3, 0.75, 0.425])


def test_reset_without_detection_fails_loudly():
    with pytest.raises(RuntimeError):
        CubeTracker().reset(None, GRIP)


def test_replace_cube_state_can_keep_true_goal_for_her():
    obs = {"observation": np.zeros(25), "achieved_goal": np.full(3, 7.0), "desired_goal": np.ones(3)}
    new = replace_cube_state(obs, np.ones(3), np.ones(3), replace_goal=False)
    np.testing.assert_allclose(new["achieved_goal"], 7.0)
    np.testing.assert_allclose(new["observation"][3:6], 1.0)


def test_tracker_reset_uses_fallback_when_cube_is_hidden():
    np.testing.assert_allclose(CubeTracker().reset(None, GRIP, fallback=GRIP), GRIP)
