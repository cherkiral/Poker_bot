# КАЛИБРОВКА ПОЗИЦИЙ КАРТ

import os
import json
import time
import cv2
import mss
import numpy as np
from dataclasses import dataclass, asdict
from ultralytics import YOLO

# === CONFIG ===
MODEL_PATH = r"/models/pokerdom_board3/weights/best.pt"
CONFIG_PATH = r"/backend/app/vision/config/card_slots.json"
os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)

MONITOR_INDEX = 1
CONF_THRESH = 0.45
CROP_SCALE = 0.9
STEP_REL = 0.002
DETECT_INTERVAL = 0.5  # seconds between YOLO detections

@dataclass
class Slot:
    cx: float
    cy: float
    w: float
    h: float
    def clamp(self):
        self.cx = min(max(self.cx, 0), 1)
        self.cy = min(max(self.cy, 0), 1)
        self.w = min(max(self.w, 0.02), 0.5)
        self.h = min(max(self.h, 0.02), 0.6)

def default_slots():
    return [
        Slot(0.18, 0.45, 0.10, 0.35),
        Slot(0.32, 0.45, 0.10, 0.35),
        Slot(0.46, 0.45, 0.10, 0.35),
        Slot(0.60, 0.45, 0.10, 0.35),
        Slot(0.74, 0.45, 0.10, 0.35),
    ]

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [Slot(**s) for s in data["slots"]], data.get("board_crop_scale", CROP_SCALE)
    return default_slots(), CROP_SCALE

def save_config(slots, scale):
    data = {
        "slots": [asdict(s) for s in slots],
        "board_crop_scale": scale
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"✅ Config saved: {CONFIG_PATH}")

def rect_from_slot(slot, W, H):
    w = int(W * slot.w)
    h = int(H * slot.h)
    cx = int(W * slot.cx)
    cy = int(H * slot.cy)
    return cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2

def main():
    slots, crop_scale = load_config()
    print("🚀 Loading YOLO model...")
    model = YOLO(MODEL_PATH)
    print("✅ Model loaded.")

    sct = mss.mss()
    monitor = sct.monitors[MONITOR_INDEX]

    selected = 0
    step = STEP_REL
    last_det = 0
    board_box = None

    print("🎬 Calibrator started. Press Q to quit, S to save.")

    while True:
        frame = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        now = time.time()

        # Run YOLO not too often
        if board_box is None or (now - last_det) > DETECT_INTERVAL:
            res = model.predict(frame, imgsz=640, conf=CONF_THRESH, verbose=False)
            if len(res[0].boxes):
                b = res[0].boxes[0].xyxy[0].cpu().numpy().astype(int)
                board_box = b
            last_det = now

        vis = frame.copy()

        if board_box is not None:
            x1, y1, x2, y2 = board_box
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            w, h = (x2 - x1), (y2 - y1)
            x1 = int(cx - w * crop_scale / 2)
            x2 = int(cx + w * crop_scale / 2)
            y1 = int(cy - h * crop_scale / 2)
            y2 = int(cy + h * crop_scale / 2)
            crop = frame[y1:y2, x1:x2]
            cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)

            H, W = crop.shape[:2]
            for i, s in enumerate(slots):
                rx1, ry1, rx2, ry2 = rect_from_slot(s, W, H)
                color = (0,0,255) if i == selected else (0,200,255)
                cv2.rectangle(crop, (rx1,ry1), (rx2,ry2), color, 2)
                cv2.putText(crop, f"#{i+1}", (rx1+4, ry1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            vis[y1:y2, x1:x2] = crop

        cv2.putText(vis, f"Selected: {selected+1} | step={step:.3f} | crop_scale={crop_scale:.2f}",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(vis, "1-5 select | Arrows move | Z/X width | C/V height | +/- step | [] crop | S save | Q quit",
                    (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

        cv2.imshow("Card Slots Calibrator", vis)

        # Use waitKeyEx for arrow keys
        key = cv2.waitKeyEx(20)
        if key == -1:
            continue

        # Exit / Save
        if key in [ord('q'), ord('Q')]:
            break
        elif key in [ord('s'), ord('S')]:
            save_config(slots, crop_scale)
        elif key in [ord(str(i)) for i in range(1,6)]:
            selected = int(chr(key)) - 1
        elif key == ord('+') or key == ord('='):
            step = min(0.05, step * 1.2)
        elif key == ord('-') or key == ord('_'):
            step = max(0.001, step / 1.2)
        elif key == ord('['):
            crop_scale = max(0.7, crop_scale - 0.02)
        elif key == ord(']'):
            crop_scale = min(1.0, crop_scale + 0.02)

        # Movement
        slot = slots[selected]
        if key == 2424832:  # Left arrow
            slot.cx -= step
        elif key == 2555904:  # Right arrow
            slot.cx += step
        elif key == 2490368:  # Up arrow
            slot.cy -= step
        elif key == 2621440:  # Down arrow
            slot.cy += step
        elif key == ord('z') or key == ord('Z'):
            slot.w -= step
        elif key == ord('x') or key == ord('X'):
            slot.w += step
        elif key == ord('c') or key == ord('C'):
            slot.h -= step
        elif key == ord('v') or key == ord('V'):
            slot.h += step

        slot.clamp()

    cv2.destroyAllWindows()
    print("🛑 Stopped.")

if __name__ == "__main__":
    main()
