"""ตรวจจับลูกบาศก์ด้วยสี (HSV + contour) แล้วหาจุดศูนย์กลาง 3D จาก depth"""
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraParams, pixels_to_world

# magenta: สีที่ไม่ซ้ำกับพื้น (เขียว) แขนกล (ฟ้า) และปุ่ม e-stop (แดง)
OBJECT_RGBA = (0.9, 0.1, 0.9, 1.0)
HSV_LOW, HSV_HIGH = (140, 80, 40), (160, 255, 255)


def paint_object(model, body_name="object0", rgba=OBJECT_RGBA):
    """เปลี่ยนสีวัตถุในโมเดลให้แยกจากฉากได้ด้วย HSV"""
    geom = model.body(body_name).geomadr[0]
    model.geom_matid[geom] = -1  # เอา material ออก ไม่เช่นนั้นจะทับ rgba
    model.geom_rgba[geom] = rgba


@dataclass(frozen=True)
class Detection:
    position: np.ndarray   # จุดศูนย์กลางโดยประมาณใน world (เมตร)
    contour: np.ndarray    # ขอบของวัตถุในภาพ (pixel)
    occluded: bool         # True = เห็นหน้าบนไม่ครบ ตำแหน่งเชื่อถือไม่ได้


class CubeDetector:
    """หาจุดศูนย์กลางลูกบาศก์ที่ทราบขนาดและวางราบบนโต๊ะ

    ใช้เฉพาะหน้าบน: ค่าเฉลี่ยของทุกจุดที่เห็นจะเอนเข้าหากล้อง
    เพราะกล้องไม่เห็นด้านหลังของวัตถุ
    ข้อจำกัด: ใช้ไม่ได้เมื่อลูกบาศก์เอียง เช่น ระหว่างถูกยก
    """

    def __init__(self, size=0.05, min_pixels=30, face_tol=0.003, size_tol=0.006):
        self.size = size
        self.min_pixels = min_pixels
        self.face_tol = face_tol   # ความหนาของชั้นที่นับเป็นหน้าบน (เมตร)
        self.size_tol = size_tol   # ด้านสั้นกว่าขนาดจริงเกินนี้ = ถูกบัง (เมตร)

    def detect(self, rgb, depth, cam: CameraParams) -> Detection | None:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, HSV_LOW, HSV_HIGH)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)

        blob = np.zeros_like(mask)
        cv2.drawContours(blob, [contour], -1, 255, cv2.FILLED)
        v, u = np.nonzero(blob & mask)
        if len(u) < self.min_pixels:
            return None

        points = pixels_to_world(u, v, depth[v, u], cam)
        # "nearest" คืนค่าของจุดจริงเสมอ การ interpolate อาจได้ค่าที่ไม่มีจุดใดอยู่ใกล้เลย
        top_z = np.percentile(points[:, 2], 98, method="nearest")
        face = points[np.abs(points[:, 2] - top_z) < self.face_tol]
        origin = face[:, :2].mean(axis=0)  # cv2 ใช้ float32 จึงลบจุดอ้างอิงออกก่อน
        (dx, dy), sides, _ = cv2.minAreaRect((face[:, :2] - origin).astype(np.float32))

        position = np.array([origin[0] + dx, origin[1] + dy, top_z - self.size / 2])
        occluded = min(sides) < self.size - self.size_tol
        return Detection(position, contour, bool(occluded))
