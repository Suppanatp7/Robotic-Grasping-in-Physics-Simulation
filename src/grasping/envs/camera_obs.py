"""แทนสถานะของวัตถุใน observation ของ Fetch ด้วยค่าที่ประมาณจากกล้อง

ลำดับใน observation["observation"] (25 ค่า) ของ gymnasium-robotics:
    0:3 grip_pos   3:6 object_pos   6:9 object_rel_pos   9:11 gripper_state
    11:14 object_rot   14:17 object_velp   17:20 object_velr   20:23 grip_velp   23:25 gripper_vel
"""
import numpy as np

GRIP, OBJ, REL, FINGERS, ROT, VELP, VELR, GRIP_VELP = (
    slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 11),
    slice(11, 14), slice(14, 17), slice(17, 20), slice(20, 23),
)


def replace_cube_state(obs, position, prev_position):
    """คืน obs ใหม่ที่ใช้ตำแหน่งวัตถุที่ให้มา

    กล้องวัดได้แค่ตำแหน่ง: ความเร็วจึงคำนวณจากผลต่างระหว่าง step
    (Fetch เก็บความเร็วเป็น "ระยะทางต่อ step" อยู่แล้ว) และถือว่าวัตถุไม่หมุน
    """
    obs = {k: v.copy() for k, v in obs.items()}
    o = obs["observation"]
    o[OBJ] = position
    o[REL] = position - o[GRIP]
    o[ROT] = 0.0
    o[VELP] = position - prev_position - o[GRIP_VELP]
    o[VELR] = 0.0
    obs["achieved_goal"] = position.copy()
    return obs


class CubeTracker:
    """รวมผลจากกล้องทีละ step ให้เป็นตำแหน่งวัตถุที่ต่อเนื่อง

    เมื่อกล้องเห็นวัตถุครบ ใช้ค่าจากกล้อง
    เมื่อเห็นไม่ครบ (ถูก gripper บัง หรือไม่พบเลย):
      - ถ้านิ้วหนีบวัตถุอยู่ ถือว่าวัตถุเคลื่อนตาม gripper ด้วย offset เดิม
      - ถ้าไม่ได้หนีบ ถือว่าวัตถุยังอยู่ที่ตำแหน่งล่าสุดที่เห็น
    การรู้ว่านิ้วหนีบอยู่ใช้ผลรวมความกว้างของนิ้วสองข้าง ซึ่งหุ่นยนต์จริงก็วัดได้จาก encoder
    (policy มักหนีบเยื้องศูนย์ นิ้วข้างหนึ่งเกือบปิดอีกข้างเปิดกว้าง แต่ผลรวมใกล้ความกว้างวัตถุ)
    """

    def __init__(self, every_step=True, trust_occluded=False, grip_width=(0.03, 0.06),
                 max_offset=0.06):
        self.every_step = every_step
        self.trust_occluded = trust_occluded  # ใช้ค่าที่ถูกบังบางส่วนด้วย (คลาดราว 2-3 ซม.)
        self.grip_width = grip_width       # ช่วงผลรวมความกว้างนิ้วเมื่อหนีบลูกบาศก์ 5 ซม. (เมตร)
        self.max_offset = max_offset       # วัตถุต้องอยู่ใกล้ gripper ขนาดนี้จึงนับว่าถูกหนีบ
        self.position = None

    def reset(self, detection, grip_pos):
        if detection is None:
            raise RuntimeError("ไม่พบวัตถุในภาพแรกของ episode")
        self.position = detection.position.copy()
        self._offset = self.position - grip_pos
        self.used_camera = 1
        return self.position

    def holding(self, fingers):
        lo, hi = self.grip_width
        # วัดจากระยะห่างของ step ก่อน เพราะ gripper อาจขยับไปแล้วหลายเซนติเมตรใน step นี้
        near = np.linalg.norm(self._offset) < self.max_offset
        return bool(lo < fingers.sum() < hi and near)

    def update(self, detection, grip_pos, fingers):
        if self.every_step and detection is not None and (self.trust_occluded or not detection.occluded):
            self.position = detection.position.copy()
            self.used_camera += 1
        elif self.holding(fingers):
            self.position = grip_pos + self._offset
        self._offset = self.position - grip_pos
        return self.position
