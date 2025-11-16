# -*- coding: utf-8 -*-
"""
test_hero_debug.py - Отладка распознавания карт hero в реальном времени
"""

import os
import json
import cv2
import numpy as np
import mss
import torch
from ultralytics import YOLO
from typing import List, Tuple, Dict, Any
import time
import hashlib
from dataclasses import dataclass

FONT = cv2.FONT_HERSHEY_SIMPLEX
DISPLAY_SCALE = 0.7


def load_json(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERR] {path}: {e}")
        return None


def crop(bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = map(int, rect)
    H, W = bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return bgr[0:1, 0:1].copy()
    return bgr[y1:y2, x1:x2].copy()


def put_label(img, text: str, org, color=(60, 200, 255)):
    fs = 0.6
    (tw, th), _ = cv2.getTextSize(text, FONT, fs, 1)
    x, y = org
    pad = 4
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + pad), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), FONT, fs, color, 1, cv2.LINE_AA)


def roi_fingerprint(img: np.ndarray) -> str:
    if img.size == 0:
        return "empty"
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    return hashlib.md5(small.tobytes()).hexdigest()


@dataclass
class CachedPred:
    label: str
    conf: float
    fingerprint: str


class BatchClassifier:
    def __init__(self, model_path: str, imgsz: int = 224, half: bool = True):
        if not model_path or not os.path.exists(model_path):
            raise SystemExit(f"[ERR] Model not found: {model_path}")
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.half = half and torch.cuda.is_available()
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self.predict([dummy])
        print(f"[OK] Model loaded: {model_path}")

    def predict(self, images_bgr: List[np.ndarray]) -> List[Tuple[str, float]]:
        DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        results = self.model.predict(
            source=images_bgr,
            imgsz=self.imgsz,
            device=DEVICE.index if hasattr(DEVICE, "index") else 0,
            half=self.half,
            verbose=False
        )
        out: List[Tuple[str, float]] = []
        for r in results:
            if hasattr(r, "probs") and r.probs is not None:
                probs = r.probs.data.float()
                conf, cls = torch.max(probs, dim=0)
                cls_name = r.names[int(cls)]
                out.append((cls_name, float(conf.item())))
            else:
                out.append(("unknown", 0.0))
        return out


# === Загружаем конфиги ===
print("[INIT] Loading configs...\n")

CONFIG_BASE = "backend/app/vision/config"
paths_cfg = load_json(os.path.join(CONFIG_BASE, "paths.json"))
hand_zones_raw = load_json(paths_cfg['HAND_ZONES'])

# Извлекаем координаты
hand_zones: List[Tuple[str, Tuple[int, int, int, int]]] = []

if isinstance(hand_zones_raw, dict) and 'zones' in hand_zones_raw:
    zones_list = hand_zones_raw['zones']
    for i, zone in enumerate(zones_list):
        if isinstance(zone, dict):
            label = zone.get('label', f'hand_{i}')
            x1, y1, x2, y2 = int(zone['x1']), int(zone['y1']), int(zone['x2']), int(zone['y2'])
            hand_zones.append((label, (x1, y1, x2, y2)))
            print(f"  {label}: ({x1}, {y1}) -> ({x2}, {y2})")

print(f"\n[OK] {len(hand_zones)} zones found\n")

# Загружаем модель
card_model_path = paths_cfg['CARD_MODEL_PATH']
monitor_index = paths_cfg.get('MONITOR_INDEX', 1)

print(f"[OK] Model: {card_model_path}")
print(f"[OK] Monitor: {monitor_index}\n")

card_clf = BatchClassifier(card_model_path, imgsz=224, half=True)

# === Захват ===
with mss.mss() as sct:
    mons = sct.monitors
    mon = mons[monitor_index]
    W, H = mon['width'], mon['height']

    print(f"[OK] Screen: {W}x{H}\n")
    print("Keys: [q] quit, [p] pause, [s] screenshot\n")

    card_cache: Dict[str, CachedPred] = {}
    paused = False
    fps = 0.0
    last_t = time.time()

    while True:
        if not paused:
            frame = np.array(sct.grab(mon))
            bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # Сбор батча
            card_batch_imgs: List[np.ndarray] = []
            card_batch_keys: List[str] = []

            for name, rect in hand_zones:
                roi = crop(bgr, rect)
                fp = roi_fingerprint(roi)
                c = card_cache.get(name)
                if c and c.fingerprint == fp:
                    continue
                card_batch_imgs.append(roi)
                card_batch_keys.append(name)

            # Инференс
            if card_batch_imgs:
                preds = card_clf.predict(card_batch_imgs)
                for (zone_name, (lbl, conf), roi_img) in zip(card_batch_keys, preds, card_batch_imgs):
                    card_cache[zone_name] = CachedPred(
                        label=lbl, conf=conf, fingerprint=roi_fingerprint(roi_img)
                    )

            # Рисуем зоны
            for name, rect in hand_zones:
                pred = card_cache.get(name)
                x1, y1, x2, y2 = rect

                if pred:
                    label = f"{name}: {pred.label} ({pred.conf:.2f})"
                    color = (0, 255, 0) if pred.conf > 0.7 else (0, 255, 255) if pred.conf > 0.5 else (0, 0, 255)
                else:
                    label = f"{name}: ?"
                    color = (200, 200, 200)

                put_label(bgr, label, (x1, y1 - 6), color)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)

            # FPS
            now = time.time()
            dt = now - last_t
            last_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)
            put_label(bgr, f"FPS: {fps:.1f}", (12, 24), (220, 220, 220))

            # Показываем
            disp = cv2.resize(bgr, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
            cv2.imshow("Hero Cards Debug", disp)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            print("\n[EXIT]")
            break
        elif k == ord('p'):
            paused = not paused
            print(f"[PAUSE] {'Paused' if paused else 'Running'}")
        elif k == ord('s'):
            cv2.imwrite("hero_debug_screenshot.png", bgr)
            print("[SAVE] Screenshot saved")

cv2.destroyAllWindows()
