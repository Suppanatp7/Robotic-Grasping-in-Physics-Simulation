import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import pytest

from grasping.perception import (
    CameraParams, CubeDetector, RGBDCamera, pixels_to_world, world_to_pixels,
)
from grasping.perception.detector import paint_object

gym.register_envs(gymnasium_robotics)


@pytest.fixture(scope="module")
def scene():
    env = gym.make("FetchPickAndPlace-v4")
    env.reset(seed=0)
    sim = env.unwrapped
    paint_object(sim.model)
    camera = RGBDCamera(sim.model, sim.data)
    yield sim, camera
    camera.close()
    env.close()


def place_cube(sim, x, y, yaw=0.0):
    quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    sim.data.joint("object0:joint").qpos[:] = [x, y, 0.425, *quat]
    mujoco.mj_forward(sim.model, sim.data)


def test_known_pixel_to_world():
    # กล้องอยู่สูง 2 m มองลงตรง ๆ: pixel ขวาของศูนย์กลาง 50 px ที่ depth 2 m, f=100 -> x = 1 m
    cam = CameraParams(100.0, 50.0, 50.0, np.array([0.0, 0.0, 2.0]), np.eye(3))
    np.testing.assert_allclose(pixels_to_world(99.5, 49.5, 2.0, cam), [[1.0, 0.0, 0.0]], atol=1e-12)


def test_projection_round_trip(scene):
    _, camera = scene
    points = np.array([[1.2, 0.6, 0.43], [1.4, 0.9, 0.6]])
    u, v, depth = world_to_pixels(points, camera.params)
    np.testing.assert_allclose(pixels_to_world(u, v, depth, camera.params), points, atol=1e-9)


def test_rendered_depth_matches_table_height(scene):
    sim, camera = scene
    place_cube(sim, 1.25, 0.6)
    _, depth = camera.capture()
    u, v, _ = world_to_pixels([1.45, 0.75, 0.4], camera.params)
    u, v = int(round(u[0])), int(round(v[0]))
    point = pixels_to_world(u, v, depth[v, u], camera.params)[0]
    assert point[2] == pytest.approx(0.4, abs=0.001)


@pytest.mark.parametrize("x", [1.2, 1.35, 1.45])
@pytest.mark.parametrize("y", [0.6, 0.9])
@pytest.mark.parametrize("yaw", [0.0, 0.5])
def test_localization_within_1cm(scene, x, y, yaw):
    sim, camera = scene
    place_cube(sim, x, y, yaw)
    det = CubeDetector().detect(*camera.capture(), camera.params)
    assert det is not None and not det.occluded
    assert np.linalg.norm(det.position - sim.data.body("object0").xpos) < 0.01


def test_cube_behind_gripper_is_not_trusted(scene):
    sim, camera = scene
    place_cube(sim, 1.22, 0.75)
    det = CubeDetector().detect(*camera.capture(), camera.params)
    assert det is None or det.occluded


def test_no_object_returns_none(scene):
    sim, camera = scene
    place_cube(sim, 1.3, -5.0)
    assert CubeDetector().detect(*camera.capture(), camera.params) is None


def test_partial_occlusion_never_uses_gripper_depth(scene):
    # ไล่ตำแหน่งรอบ gripper ซึ่งวัตถุถูกบังบางส่วน: ห้ามคืน NaN หรือความสูงของ gripper
    sim, camera = scene
    for x in np.linspace(1.19, 1.26, 8):
        for y in np.linspace(0.65, 0.85, 21):
            place_cube(sim, x, y)
            det = CubeDetector().detect(*camera.capture(), camera.params)
            if det is None:
                continue
            assert np.isfinite(det.position).all(), (x, y)
            assert det.position[2] < 0.43, (x, y)
            if not det.occluded:
                error = np.linalg.norm(det.position - sim.data.body("object0").xpos)
                assert error < 0.01, (x, y)
