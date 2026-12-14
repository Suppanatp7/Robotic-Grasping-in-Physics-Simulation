"""กล้อง RGB-D จำลองใน MuJoCo และการแปลงพิกัด pixel + depth <-> world"""
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class CameraParams:
    """intrinsics แบบ pinhole และ pose ของกล้องใน world frame

    แกนกล้องของ MuJoCo: +x ขวา, +y ขึ้น, มองไปทาง -z
    """
    f: float               # focal length (pixel) เท่ากันทั้งสองแกน
    cx: float
    cy: float
    position: np.ndarray   # (3,)
    rotation: np.ndarray   # (3, 3) camera -> world


def pixels_to_world(u, v, depth, cam: CameraParams) -> np.ndarray:
    """แปลง pixel (u=คอลัมน์, v=แถว) + depth ตามแกนกล้อง (เมตร) -> จุดใน world (N, 3)"""
    u, v, depth = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (u, v, depth))
    # +0.5 เพราะ index ของ pixel ชี้ที่มุม ไม่ใช่กึ่งกลาง pixel
    x = (u + 0.5 - cam.cx) * depth / cam.f
    y = -(v + 0.5 - cam.cy) * depth / cam.f
    return np.stack([x, y, -depth], axis=-1) @ cam.rotation.T + cam.position


def world_to_pixels(points, cam: CameraParams):
    """ฟังก์ชันผกผันของ pixels_to_world: คืน (u, v, depth)"""
    p = (np.atleast_2d(points) - cam.position) @ cam.rotation
    depth = -p[:, 2]
    u = p[:, 0] * cam.f / depth + cam.cx - 0.5
    v = -p[:, 1] * cam.f / depth + cam.cy - 0.5
    return u, v, depth


class RGBDCamera:
    """เรนเดอร์ RGB และ depth (เมตร) จากกล้องที่มีชื่ออยู่ในโมเดล"""

    def __init__(self, model, data, name="external_camera_0", width=480, height=480):
        self.model, self.data, self.name = model, data, name
        self.width, self.height = width, height
        self._cam_id = model.camera(name).id
        # ปิด anti-aliasing เฉพาะกล้องนี้: สีที่ขอบจะผสมกันแต่ depth ไม่ผสม ทำให้ pixel ขอบของ
        # gripper มีสีของวัตถุแต่มี depth ของ gripper
        quality = model.vis.quality
        offsamples, quality.offsamples = quality.offsamples, 0
        try:
            self._renderer = mujoco.Renderer(model, height, width)
        finally:
            quality.offsamples = offsamples
        # ซ่อน site ทั้งหมด: จุดเป้าหมายสีแดงเป็นแค่ตัวช่วยแสดงผล กล้องจริงมองไม่เห็น
        self._option = mujoco.MjvOption()
        self._option.sitegroup[:] = 0

    @property
    def params(self) -> CameraParams:
        fovy = np.deg2rad(self.model.cam_fovy[self._cam_id])
        return CameraParams(
            f=self.height / 2 / np.tan(fovy / 2),
            cx=self.width / 2,
            cy=self.height / 2,
            position=self.data.cam_xpos[self._cam_id].copy(),
            rotation=self.data.cam_xmat[self._cam_id].reshape(3, 3).copy(),
        )

    def capture(self):
        """คืน (rgb uint8 HxWx3, depth float HxW หน่วยเมตร)"""
        r = self._renderer
        r.update_scene(self.data, camera=self.name, scene_option=self._option)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        try:
            depth = r.render().copy()
        finally:
            r.disable_depth_rendering()
        return rgb, depth

    def close(self):
        self._renderer.close()
