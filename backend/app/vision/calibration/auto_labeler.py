import os
import cv2
import mss
import json
import numpy as np
from datetime import datetime
from ultralytics import YOLO
import time

# === CONFIG ===
MODEL_PATH = r"/models/pokerdom_board3/weights/best.pt"
CONFIG_PATH = r"/backend/app/vision/config/card_slots.json"
SAVE_DIR = r"/backend/app/vision/data/cards_raw"
os.makedirs(SAVE_DIR, exist_ok=True)

MONITOR_INDEX = 1
CONF_THRESH = 0.5
SCREENSHOT_INTERVAL = 5  # seconds

# === LOAD CARD SLOT CONFIG ===
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = json.load(f)
SLOTS = cfg["slots"]
CROP_SCALE = cfg.get("board_crop_scale", 0.9)

print(f"✅ Loaded slot config from {CONFIG_PATH}")

# === YOLO MODEL ===
print("🚀 Loading board detector...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded")

sct = mss.mss()
monitor = sct.monitors[MONITOR_INDEX]
print("🎬 Running. Press Q to quit.")


def rect_from_slot(slot, W, H):
    w = int(W * slot["w"])
    h = int(H * slot["h"])
    cx = int(W * slot["cx"])
    cy = int(H * slot["cy"])
    return cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2


def has_cards(board_crop):
    """Detect bright rectangular areas (white cards)."""
    gray = cv2.cvtColor(board_crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    white_ratio = np.sum(mask == 255) / mask.size
    return white_ratio > 0.04  # tweak this threshold if needed


last_save_time = 0

while True:
    frame = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    results = model.predict(frame, imgsz=640, conf=CONF_THRESH, verbose=False)
    annotated = frame.copy()

    if len(results[0].boxes) > 0:
        box = results[0].boxes[0].xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = map(int, box)

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        w, h = (x2 - x1), (y2 - y1)
        x1 = int(cx - w * CROP_SCALE / 2)
        x2 = int(cx + w * CROP_SCALE / 2)
        y1 = int(cy - h * CROP_SCALE / 2)
        y2 = int(cy + h * CROP_SCALE / 2)
        crop = frame[y1:y2, x1:x2]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if has_cards(crop):
            current_time = time.time()
            if current_time - last_save_time >= SCREENSHOT_INTERVAL:
                H, W = crop.shape[:2]
                for i, slot in enumerate(SLOTS):
                    rx1, ry1, rx2, ry2 = rect_from_slot(slot, W, H)
                    color = (0, 0, 255)

                    card_crop = crop[ry1:ry2, rx1:rx2]
                    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_card{i+1}.png"
                    cv2.imwrite(os.path.join(SAVE_DIR, name), card_crop)

                print(f"💾 Saved 5 card crops at {datetime.now().strftime('%H:%M:%S')}")
                last_save_time = current_time

            cv2.putText(crop, "Cards detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Board + Card Crops", crop)
        else:
            cv2.putText(crop, "No cards detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Board + Card Crops", crop)
    else:
        cv2.imshow("Board + Card Crops", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
print("🛑 Stopped.")
