# -*- coding: utf-8 -*-
"""
КАЛИБРОВКА ЗОН БАННЕРОВ ИГРОКОВ

Источник зон: config_loader.load_all_configs()
Пытаемся найти один из ключей: BANNER_ZONES | PLAYER_ZONE | player_zone | player_positions
Поддерживаем форматы: list[dict|[x1,y1,x2,y2]] | dict[player->rect] | dict{..., "zones":[...]} | dict{..., "rect":...}

Сохранение: backend/app/vision/config/banner_zones.json (новый файл)

Управление:
  [Tab] / [Shift+Tab] — переключение между зонами
  [1..9]              — перейти к зоне по номеру (если есть)
  Стрелки             — сдвиг зоны
  Z / X               — уменьшить/увеличить ширину
  C / V               — уменьшить/увеличить высоту
  + / -               — изменить шаг
  S                   — сохранить JSON
  Q                   — выйти
"""

import os
import json
from dataclasses import dataclass
from typing import List, Dict, Optional, Any

import cv2
import mss
import numpy as np

from backend.app.vision.config import config_loader

# ---------- НАСТРОЙКИ ----------
SAVE_PATH = r"backend/app/vision/config/banner_zones.json"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

MONITOR_INDEX = 1
DISPLAY_SCALE = 0.7
STEP_REL = 0.0015      # доля диагонали экрана
MIN_W, MIN_H = 8, 8
LINE_H = 22

# ---------- СТРУКТУРЫ ----------
@dataclass
class Rect:
    x1: int; y1: int; x2: int; y2: int
    def clamp(self, W: int, H: int):
        self.x1 = max(0, min(self.x1, W - 1))
        self.y1 = max(0, min(self.y1, H - 1))
        self.x2 = max(0, min(self.x2, W - 1))
        self.y2 = max(0, min(self.y2, H - 1))
        if self.x2 <= self.x1 + MIN_W: self.x2 = min(W - 1, self.x1 + MIN_W)
        if self.y2 <= self.y1 + MIN_H: self.y2 = min(H - 1, self.y1 + MIN_H)

@dataclass
class BannerZone:
    name: str           # "P1 banner", "P2 banner", ...
    rect: Rect
    player_idx: Optional[int] = None  # 1..N, если понятно

# ---------- УТИЛИТЫ ----------
def to_rect(obj: Any) -> Optional[Rect]:
    if obj is None:
        return None
    if isinstance(obj, (list, tuple)) and len(obj) == 4:
        x1, y1, x2, y2 = obj
        return Rect(int(x1), int(y1), int(x2), int(y2))
    if isinstance(obj, dict):
        if "rect" in obj:
            return to_rect(obj["rect"])
        keys = ("x1", "y1", "x2", "y2")
        if all(k in obj for k in keys):
            return Rect(int(obj["x1"]), int(obj["y1"]), int(obj["x2"]), int(obj["y2"]))
    return None

def label_of(item: Any, default: str) -> str:
    if isinstance(item, dict):
        for k in ("name", "label", "title", "id", "player"):
            if k in item and item[k]:
                return str(item[k])
    return default

def load_banner_zones() -> List[BannerZone]:
    cfg = config_loader.load_all_configs()
    candidates = ["BANNER_ZONES", "PLAYER_ZONE", "player_zone", "player_positions"]
    src = None
    chosen_key = None
    for k in candidates:
        if k in cfg:
            src = cfg[k]
            chosen_key = k
            break
    zones: List[BannerZone] = []
    if src is None:
        return zones

    # Если словарь: возможны варианты player->rect или вложенные коллекции
    if isinstance(src, dict):
        # Вариант: {"zones":[...]} / {"items":[...]} / {"list":[...]}
        for inner in ("zones", "items", "list"):
            if inner in src and isinstance(src[inner], (list, tuple)):
                src = src[inner]
                break
        else:
            # Вариант: словарь player->rect
            # Попробуем разобрать все значения как координаты
            tmp = []
            for k, v in src.items():
                r = to_rect(v)
                if r:
                    try:
                        idx = int(k)
                    except Exception:
                        idx = None
                    name = f"P{idx} banner" if idx else f"{k} banner"
                    tmp.append(BannerZone(name=name, rect=r, player_idx=idx))
            if tmp:
                return sorted(tmp, key=lambda z: (z.player_idx or 9999, z.name))

    # Список элементов
    if isinstance(src, (list, tuple)):
        for i, it in enumerate(src, start=1):
            r = to_rect(it)
            if not r and isinstance(it, dict):
                # иногда координаты лежат под другими ключами
                for alt in ("bbox", "box", "coords"):
                    if alt in it:
                        r = to_rect(it[alt])
                        if r: break
            if r:
                name = label_of(it, default=f"P{i} banner")
                # вытащим индекс игрока, если есть
                idx = None
                if isinstance(it, dict):
                    for key in ("player_idx", "player", "index", "i"):
                        if key in it:
                            try:
                                idx = int(it[key])
                            except Exception:
                                pass
                            break
                zones.append(BannerZone(name=name, rect=r, player_idx=idx))

    # Финальный порядок: сначала по player_idx (если есть), потом по имени
    zones.sort(key=lambda z: (z.player_idx is None, z.player_idx or 0, z.name))
    return zones

def save_banner_zones(zs: List[BannerZone]):
    """
    Сохраняем компактно, но информативно:
    [
      {"name":"P1 banner","player_idx":1,"x1":...,"y1":...,"x2":...,"y2":...},
      ...
    ]
    """
    data = []
    for z in zs:
        data.append({
            "name": z.name,
            "player_idx": z.player_idx,
            "x1": int(z.rect.x1), "y1": int(z.rect.y1),
            "x2": int(z.rect.x2), "y2": int(z.rect.y2),
        })
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✅ Banner-зоны сохранены в: {SAVE_PATH}")

def draw_text(bg, text, org, color=(255,255,255)):
    cv2.putText(bg, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(bg, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

# ---------- ОСНОВНОЙ ЦИКЛ ----------
def main():
    zones = load_banner_zones()
    if not zones:
        raise SystemExit("[ERR] Не нашёл ни одной баннер-зоны в конфиге.")

    with mss.mss() as sct:
        mons = sct.monitors
        if MONITOR_INDEX >= len(mons):
            raise SystemExit(f"[ERR] MONITOR_INDEX={MONITOR_INDEX} недоступен; есть 0..{len(mons)-1}")
        mon = mons[MONITOR_INDEX]

        selected = 0
        step_px = None

        print(f"🎬 Banner Calibrator: зон = {len(zones)}. Q — выход, S — сохранить.")

        while True:
            frame = np.array(sct.grab(mon))
            vis = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            H, W = vis.shape[:2]

            if step_px is None:
                diag = int((W**2 + H**2)**0.5)
                step_px = max(1, int(diag * STEP_REL))

            # рисуем зоны
            for i, z in enumerate(zones):
                color = (0, 120, 255) if i != selected else (0, 255, 0)
                cv2.rectangle(vis, (z.rect.x1, z.rect.y1), (z.rect.x2, z.rect.y2), color, 2)
                label = f"{i+1:02d} | {z.name} [{z.rect.x1},{z.rect.y1},{z.rect.x2},{z.rect.y2}]"
                y = 20 + i * LINE_H
                if y < H - 10:
                    draw_text(vis, label, (10, y))

            draw_text(
                vis,
                f"Selected {selected+1}/{len(zones)}  step={step_px}px   Q:quit S:save  Arrows/Z/X/C/V/+-  Tab/Shift+Tab",
                (10, H - 12)
            )

            disp = cv2.resize(vis, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
            cv2.imshow("Banner Zones Calibrator", disp)

            key = cv2.waitKeyEx(20)
            if key == -1:
                continue

            # выход/сохранение
            if key in (ord('q'), ord('Q')):
                break
            if key in (ord('s'), ord('S')):
                save_banner_zones(zones)
                continue

            # выбор по цифрам
            if key in [ord(str(d)) for d in range(1, 10)]:
                idx = int(chr(key)) - 1
                if idx < len(zones):
                    selected = idx
                continue

            # табы
            if key == 9:           # Tab
                selected = (selected + 1) % len(zones); continue
            if key == 353:         # Shift+Tab (иногда другой код)
                selected = (selected - 1) % len(zones); continue
            if key == 2162688:     # PageUp
                selected = (selected - 1) % len(zones); continue
            if key == 2228224:     # PageDown
                selected = (selected + 1) % len(zones); continue

            # шаг
            if key in (ord('+'), ord('=')):
                step_px = min(int(step_px * 1.2) + 1, max(W, H)); continue
            if key in (ord('-'), ord('_')):
                step_px = max(1, int(step_px / 1.2)); continue

            # движение/ресайз
            z = zones[selected]
            if key == 2424832:   # ←
                z.rect.x1 -= step_px; z.rect.x2 -= step_px
            elif key == 2555904: # →
                z.rect.x1 += step_px; z.rect.x2 += step_px
            elif key == 2490368: # ↑
                z.rect.y1 -= step_px; z.rect.y2 -= step_px
            elif key == 2621440: # ↓
                z.rect.y1 += step_px; z.rect.y2 += step_px
            elif key in (ord('z'), ord('Z')):
                z.rect.x2 -= step_px
            elif key in (ord('x'), ord('X')):
                z.rect.x2 += step_px
            elif key in (ord('c'), ord('C')):
                z.rect.y2 -= step_px
            elif key in (ord('v'), ord('V')):
                z.rect.y2 += step_px

            z.rect.clamp(W, H)

        cv2.destroyAllWindows()
        print("🛑 Stopped.")

if __name__ == "__main__":
    main()
