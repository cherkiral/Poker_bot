import os
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np

from backend.app.vision.config import config_loader

SAVE_PATH = r"backend/app/vision/config/ocr_zones.json"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

SCREENSHOTS_PATH = r"D:\Code\Poker_bot\screenshots"
DISPLAY_SCALE = 1.0
STEP_REL = 0.004
MIN_W, MIN_H = 6, 6
LINE_H = 22

@dataclass
class Rect:
    x1: int; y1: int; x2: int; y2: int
    def clamp(self, W: int, H: int):
        self.x1 = max(0, min(self.x1, W-1))
        self.y1 = max(0, min(self.y1, H-1))
        self.x2 = max(0, min(self.x2, W-1))
        self.y2 = max(0, min(self.y2, H-1))
        if self.x2 <= self.x1 + MIN_W: self.x2 = min(W-1, self.x1 + MIN_W)
        if self.y2 <= self.y1 + MIN_H: self.y2 = min(H-1, self.y1 + MIN_H)

@dataclass
class Zone:
    group: str
    name: str
    rect: Rect
    player_idx: Optional[int] = None
    slot_key: Optional[str] = None

def to_rect(obj) -> Optional[Rect]:
    if obj is None: return None
    if isinstance(obj, (list, tuple)) and len(obj) == 4:
        x1, y1, x2, y2 = map(int, obj)
        return Rect(x1, y1, x2, y2)
    if isinstance(obj, dict):
        for k in ("x1","y1","x2","y2"):
            if k not in obj:
                break
        else:
            return Rect(int(obj["x1"]), int(obj["y1"]), int(obj["x2"]), int(obj["y2"]))
    return None

def load_zones_from_cfg() -> List[Zone]:
    cfg = config_loader.load_all_configs()
    zones: List[Zone] = []
    bk = cfg.get("BANK_ZONES")
    if isinstance(bk, dict):
        for k in ("bank", "preflop_bank"):
            r = to_rect(bk.get(k))
            if r:
                zones.append(Zone(group="bank", name=k, rect=r))
    players = cfg.get("PLAYERS_CFG", [])
    if isinstance(players, list):
        for i, p in enumerate(players, start=1):
            if isinstance(p, dict):
                for key in ("stack", "bet"):
                    r = to_rect(p.get(key))
                    if r:
                        zones.append(Zone(group="players", name=f"P{i} {key}", rect=r,
                                          player_idx=i, slot_key=key))
    return zones

def save_zones(zones: List[Zone]):
    out_bank: Dict[str, List[int]] = {}
    by_player: Dict[int, Dict[str, List[int]]] = {}
    for z in zones:
        rect_list = [int(z.rect.x1), int(z.rect.y1), int(z.rect.x2), int(z.rect.y2)]
        if z.group == "bank":
            out_bank[z.name] = rect_list
        elif z.group == "players" and z.player_idx and z.slot_key:
            by_player.setdefault(z.player_idx, {})
            by_player[z.player_idx][z.slot_key] = rect_list
    players_out = []
    for idx in sorted(by_player.keys()):
        entry = {"index": idx}
        entry.update(by_player[idx])
        players_out.append(entry)
    data = {"bank": out_bank, "players": players_out}
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✅ OCR-зоны сохранены в: {SAVE_PATH}")

def draw_text(bg, text, org, color=(255,255,255)):
    cv2.putText(bg, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(bg, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

def main():
    zones = load_zones_from_cfg()
    if not zones:
        raise SystemExit("[ERR] Не удалось найти ни одной OCR-зоны в конфиге.")

    # Получаем список скриншотов
    ss_files = [os.path.join(SCREENSHOTS_PATH, f)
                for f in sorted(os.listdir(SCREENSHOTS_PATH))
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not ss_files:
        raise SystemExit(f"[ERR] В папке {SCREENSHOTS_PATH} нет изображений.")

    idx_img = 0
    selected = 0
    step_px = None
    multi_num = ""  # Для ввода номера зоны с клавиатуры

    print(f"🎬 OCR Calibrator: найдено зон = {len(zones)}. Q — выход, S — сохранить. Всего скринов: {len(ss_files)}")

    while True:
        img = cv2.imread(ss_files[idx_img])
        if img is None:
            print(f"[ERR] Не удалось открыть: {ss_files[idx_img]}")
            idx_img = (idx_img + 1) % len(ss_files)
            continue

        vis = img.copy()
        H, W = vis.shape[:2]

        if step_px is None:
            diag = (W**2 + H**2) ** 0.5
            step_px = max(1, int(diag * STEP_REL))

        # z — текущая выделенная зона
        for i, z in enumerate(zones):
            color = (0, 80, 255) if i != selected else (0, 255, 0)
            cv2.rectangle(vis, (z.rect.x1, z.rect.y1), (z.rect.x2, z.rect.y2), color, 2)
            label = f"{i+1:02d} | {z.group}:{z.name} [{z.rect.x1},{z.rect.y1},{z.rect.x2},{z.rect.y2}]"
            y = 20 + i * LINE_H
            if y < H - 10:
                draw_text(vis, label, (10, y), (255,255,255))

        # Текущий скрин и зона
        draw_text(vis, f"Screen {idx_img+1}/{len(ss_files)} ({os.path.basename(ss_files[idx_img])}) Selected zone: {selected+1}/{len(zones)}   step={step_px}px   [Q]uit [S]ave [Arrows/Z/X/C/V/+/−] [Tab/Shift+Tab] [PageUp/PageDown: img] [Backspace: ввод зоны]",
                  (10, H - 12), (255,255,255))

        disp = cv2.resize(vis, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
        cv2.imshow("OCR Zones Calibrator", disp)

        key = cv2.waitKeyEx(20)
        if key == -1:
            continue

        if multi_num and (48 <= key <= 57):  # Цифры при вводе номера зоны
            multi_num += chr(key)
            continue
        if multi_num and key in (13, 10):    # Enter — завершить ввод
            try:
                idx = int(multi_num) - 1
                if 0 <= idx < len(zones):
                    selected = idx
            except Exception:
                pass
            multi_num = ""
            continue
        if key == 8:  # Backspace — начать ввод большой зоны
            multi_num = ""
            print("Введите номер зоны с клавиатуры, потом Enter.")
            continue

        # PageUp/PageDown — листаем скриншоты
        if key in (2162688, ord('a')):
            idx_img = (idx_img - 1) % len(ss_files)
            continue
        if key in (2228224, ord('d')):
            idx_img = (idx_img + 1) % len(ss_files)
            continue

        # Классическое управление зонами
        if key in (ord('q'), ord('Q')):
            break
        elif key in (ord('s'), ord('S')):
            save_zones(zones)
            continue

        # Tab/ShiftTab/PageUp/PageDown для зон
        if key == 9:  # Tab
            selected = (selected + 1) % len(zones)
            continue
        if key == 353:
            selected = (selected - 1) % len(zones)
            continue

        # ± шаг
        if key in (ord('+'), ord('=')):
            step_px = min(int(step_px * 1.2) + 1, max(W, H))
            continue
        if key in (ord('-'), ord('_')):
            step_px = max(1, int(step_px / 1.2))
            continue

        # Движение/ресайз
        z = zones[selected]
        if key == 2424832:   # ←
            z.rect.x1 -= step_px; z.rect.x2 -= step_px
        elif key == 2555904: # →
            z.rect.x1 += step_px; z.rect.x2 += step_px
        elif key == 2490368: # ↑
            z.rect.y1 -= step_px; z.rect.y2 -= step_px
        elif key == 2621440: # ↓
            z.rect.y1 += step_px; z.rect.y2 += step_px
        elif key in (ord('z'), ord('Z')):  # ширина -
            z.rect.x2 -= step_px
        elif key in (ord('x'), ord('X')):  # ширина +
            z.rect.x2 += step_px
        elif key in (ord('c'), ord('C')):  # высота -
            z.rect.y2 -= step_px
        elif key in (ord('v'), ord('V')):  # высота +
            z.rect.y2 += step_px
        z.rect.clamp(W, H)

    cv2.destroyAllWindows()
    print("🛑 Stopped.")

if __name__ == "__main__":
    main()
