# -*- coding: utf-8 -*-
"""
GPU-классификация баннеров игроков и карт (борд + карманные героя) + дилер.
- Захват экрана (mss) по MONITOR_INDEX
- Кадр -> нарезаем ROI из конфигов: BANNER_ZONES, BOARD_SLOTS, HAND_ZONES, DEALER_ZONES
- Батчим в один прогон на GPU для каждой модели (баннеры отдельно, карты отдельно, дилер отдельно)
- FP16, cudnn.benchmark, fingerprint-кэш, чтобы не гонять неизменившиеся ROI
- Горячие клавиши: [q] выход, [p] пауза
"""

import os
import json
import time
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import cv2
import mss
import numpy as np
import torch

# === пробуем стандартный лоадер ===
CFG_LOADER_OK = True
try:
    from backend.app.vision.config import config_loader  # пути/зоны/модели и прочее
except Exception:
    CFG_LOADER_OK = False

# ---------------- GPU / Torch ----------------
if not torch.cuda.is_available():
    raise SystemExit("[ERR] CUDA недоступна. Установи PyTorch с поддержкой CUDA.")
torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda:0")

# ---------------- Ultralytics ----------------
try:
    from ultralytics import YOLO
except Exception as e:
    raise SystemExit(
        "[ERR] Нужен пакет 'ultralytics' (YOLO). Установи: pip install ultralytics\n"
        f"Причина: {e}"
    )

# ---------------- Параметры окна ----------------
DISPLAY_SCALE = 0.8
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ---------------- Утилиты JSON/нормализации ----------------
def load_json(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def _as_xyxy(v) -> Optional[List[int]]:
    if v is None:
        return None
    if isinstance(v, (list, tuple)) and len(v) == 4:
        x1, y1, x2, y2 = v
        return [int(x1), int(y1), int(x2), int(y2)]
    if isinstance(v, dict):
        if "rect" in v:
            return _as_xyxy(v["rect"])
        need = ("x1", "y1", "x2", "y2")
        if all(k in v for k in need):
            return [int(v["x1"]), int(v["y1"]), int(v["x2"]), int(v["y2"])]
    return None

def normalize_zone_list(obj) -> List[List[int]]:
    """Любые форматы -> список [x1,y1,x2,y2]."""
    if obj is None:
        return []
    # list
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            r = _as_xyxy(item)
            if r:
                out.append(r)
        return out
    # dict {"zones":[...]} или {"P1":[...], ...}
    if isinstance(obj, dict):
        if isinstance(obj.get("zones"), list):
            return normalize_zone_list(obj["zones"])
        out = []
        for v in obj.values():
            r = _as_xyxy(v)
            if r:
                out.append(r)
        return out
    return []

def first_existing(*paths: str) -> Optional[str]:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None

# ---------------- Хелперы картинки ----------------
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

def as_rect(obj: Any) -> Optional[Tuple[int, int, int, int]]:
    if obj is None:
        return None
    if isinstance(obj, (list, tuple)) and len(obj) == 4:
        x1, y1, x2, y2 = obj
        return int(x1), int(y1), int(x2), int(y2)
    if isinstance(obj, dict):
        if "rect" in obj:
            return as_rect(obj["rect"])
        keys = ("x1", "y1", "x2", "y2")
        if all(k in obj for k in keys):
            return int(obj["x1"]), int(obj["y1"]), int(obj["x2"]), int(obj["y2"])
    return None

def item_label(d: Dict[str, Any], default: str = "zone") -> str:
    for k in ("name", "label", "slot", "player", "id", "title"):
        if k in d and d[k]:
            return str(d[k])
    return default

def collect_zones(cfg: Dict[str, Any], possible_keys: List[str], default_group_label: str) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    zones: List[Tuple[str, Tuple[int, int, int, int]]] = []
    src = None
    chosen_key = None
    for k in possible_keys:
        if k in cfg:
            src = cfg[k]
            chosen_key = k
            break
    if src is None:
        return zones

    if isinstance(src, dict):
        for inner in ("zones", "items", "slots", "list"):
            if inner in src and isinstance(src[inner], (list, tuple)):
                src = src[inner]
                break

    if isinstance(src, (list, tuple)):
        for i, it in enumerate(src, start=1):
            rect = as_rect(it)
            if rect is None and isinstance(it, dict):
                for alt in ("rect", "bbox", "box", "coords"):
                    if alt in it:
                        rect = as_rect(it[alt])
                        if rect is not None:
                            break
            if rect is not None:
                name = default_group_label
                if isinstance(it, dict):
                    name = item_label(it, default=f"{default_group_label}_{i}")
                else:
                    name = f"{default_group_label}_{i}"
                zones.append((name, rect))
    else:
        print(f"[WARN] Ключ '{chosen_key}' есть, но формат не list/dict. Пропускаю.")

    return zones

def extract_dealer_zones(dealer_list) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """Извлечение дилерских зон из списка прямоугольников"""
    dealer_items = []
    if not dealer_list:
        return dealer_items
    for d in dealer_list:
        # Ожидаем формат: {"zone": "name", "x1": ..., "y1": ..., "x2": ..., "y2": ...}
        if all(k in d for k in ("x1", "y1", "x2", "y2")):
            x1 = int(d["x1"])
            y1 = int(d["y1"])
            x2 = int(d["x2"])
            y2 = int(d["y2"])
            name = str(d.get("zone", "dealer"))
            rect = (x1, y1, x2, y2)
            dealer_items.append((name, rect))
        else:
            # Fallback для старого формата (center + roi_size)
            if "x" in d and "y" in d:
                x = int(d.get("x", 0))
                y = int(d.get("y", 0))
                name = str(d.get("zone", "dealer"))
                roi_size = 96
                rect = (max(0, x - roi_size // 2), max(0, y - roi_size // 2), x + roi_size // 2, y + roi_size // 2)
                dealer_items.append((name, rect))
    return dealer_items


# ---------------- Классификатор ----------------
@dataclass
class CachedPred:
    label: str
    conf: float
    fingerprint: str
    ts: float

class BatchClassifier:
    def __init__(self, model_path: str, imgsz: int = 224, half: bool = True):
        if not model_path:
            raise SystemExit("[ERR] Путь к модели пуст. Проверь конфиги (BANNER_MODEL_PATH/CARD_MODEL_PATH/DEALER_MODEL_PATH).")
        self.model = YOLO(model_path)  # классификация
        self.imgsz = imgsz
        self.half = half and torch.cuda.is_available()
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self.predict([dummy])

    def predict(self, images_bgr: List[np.ndarray]) -> List[Tuple[str, float]]:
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

# ---------------- Безопасная загрузка конфигов ----------------
def load_all_configs_safe() -> Dict[str, Any]:
    """
    1) Пытаемся через config_loader.load_all_configs()
    2) Если упало — читаем paths.json и отдельные файлы зон/путей и собираем cfg сами.
    """
    # 1) основной путь
    if CFG_LOADER_OK:
        try:
            return config_loader.load_all_configs()
        except Exception as e:
            print(f"[WARN] config_loader.load_all_configs() упал: {e}")

    # 2) фолбэк
    cfg: Dict[str, Any] = {}

    # базовые пути
    default_cfg_dir = os.path.join("backend", "app", "vision", "config")
    paths_path = first_existing(
        os.path.join(default_cfg_dir, "paths.json"),
        "paths.json"
    )
    paths = load_json(paths_path) or {}

    # мониторы/задержка (необязательны)
    cfg["MONITOR_INDEX"] = (paths.get("MONITOR_INDEX") if isinstance(paths, dict) else None) or 1
    cfg["DELAY"] = (paths.get("DELAY") if isinstance(paths, dict) else None) or 0.10
    cfg["PATHS"] = paths

    # модели
    for key in ("BANNER_MODEL_PATH", "CARD_MODEL_PATH", "DEALER_MODEL_PATH"):
        v = (paths.get(key) if isinstance(paths, dict) else None) or ""
        cfg[key] = v

    # возможные файлы зон
    banner_path = first_existing(
        paths.get("BANNER_ZONES") if isinstance(paths, dict) else None,
        os.path.join(default_cfg_dir, "banner_zones.json"),
        os.path.join(default_cfg_dir, "player_zone.json"),
        os.path.join(default_cfg_dir, "player_positions.json"),
    )
    board_path = first_existing(
        paths.get("BOARD_SLOTS") if isinstance(paths, dict) else None,
        os.path.join(default_cfg_dir, "board_slots.json"),
        os.path.join(default_cfg_dir, "card_slots.json"),
    )
    hand_path = first_existing(
        paths.get("PLAYER_CARD_SLOTS") if isinstance(paths, dict) else None,
        os.path.join(default_cfg_dir, "player_card_slots.json"),
        os.path.join(default_cfg_dir, "player_cards.json"),
        os.path.join(default_cfg_dir, "hand_zones.json"),
    )

    # читаем и кладём в удобные ключи
    if banner_path:
        b_raw = load_json(banner_path)
        cfg["BANNER_ZONES"] = normalize_zone_list(b_raw)
    if board_path:
        brd_raw = load_json(board_path)
        cfg["BOARD_SLOTS"] = normalize_zone_list(brd_raw)
    if hand_path:
        h_raw = load_json(hand_path)
        cfg["HAND_ZONES"] = normalize_zone_list(h_raw)
        cfg["PLAYER_CARD_SLOTS"] = cfg["HAND_ZONES"]

    return cfg

# ---------------- Основная логика ----------------
def main():
    cfg = load_all_configs_safe()
    print("[CONFIG] Конфиги загружены (safe).")

    monitor_index: int = int(cfg.get("MONITOR_INDEX", 1))
    delay_s: float = float(cfg.get("DELAY", 0.10))

    # --- ЗОНЫ: поддерживаем разные варианты ключей/форматов ---
    banner_items = collect_zones(
        cfg,
        possible_keys=["BANNER_ZONES", "PLAYER_BANNER_ZONES", "PLAYER_ZONE", "player_zone", "player_positions"],
        default_group_label="banner"
    )
    board_slots = collect_zones(
        cfg,
        possible_keys=["BOARD_SLOTS", "CARD_SLOTS", "board_slots", "card_slots"],
        default_group_label="board"
    )
    hand_zones = collect_zones(
        cfg,
        possible_keys=["HAND_ZONES", "PLAYER_CARD_SLOTS", "player_card_slots", "player_cards", "hand_zones"],
        default_group_label="hand"
    )
    dealer_items = extract_dealer_zones(cfg.get("DEALER_ZONES", []))

    print(f"[CONFIG] Найдено: banners={len(banner_items)}, board={len(board_slots)}, hand={len(hand_zones)}, dealer={len(dealer_items)}")
    if not banner_items and not board_slots and not hand_zones:
        raise SystemExit("[ERR] Ни одной зоны не найдено. Проверь JSONы с зонами и ключи.")

    # --- МОДЕЛИ: прямые ключи и nested в PATHS ---
    banner_model_path: str = str(
        cfg.get("BANNER_MODEL_PATH")
        or (cfg.get("PATHS", {}) or {}).get("BANNER_MODEL_PATH")
        or (cfg.get("paths", {}) or {}).get("banner_model_path")
        or ""
    )
    card_model_path: str = str(
        cfg.get("CARD_MODEL_PATH")
        or (cfg.get("PATHS", {}) or {}).get("CARD_MODEL_PATH")
        or (cfg.get("paths", {}) or {}).get("card_model_path")
        or ""
    )
    dealer_model_path: str = str(
        cfg.get("DEALER_MODEL_PATH")
        or (cfg.get("PATHS", {}) or {}).get("DEALER_MODEL_PATH")
        or (cfg.get("paths", {}) or {}).get("dealer_model_path")
        or ""
    )

    if not banner_model_path:
        print("[WARN] BANNER_MODEL_PATH не найден.")
    if not card_model_path:
        print("[WARN] CARD_MODEL_PATH не найден.")
    if not banner_model_path and not card_model_path:
        raise SystemExit("[ERR] Не заданы пути к моделям (баннеры/карты).")

    banner_clf = BatchClassifier(banner_model_path, imgsz=224, half=True) if banner_model_path else None
    card_clf = BatchClassifier(card_model_path, imgsz=224, half=True) if card_model_path else None
    dealer_clf = BatchClassifier(dealer_model_path, imgsz=96, half=True) if dealer_model_path else None

    # Кэши отпечатков -> предсказания
    banner_cache: Dict[str, CachedPred] = {}
    card_cache: Dict[str, CachedPred] = {}
    dealer_cache: Dict[str, CachedPred] = {}

    paused = False
    last_t = time.time()
    fps = 0.0

    with mss.mss() as sct:
        mons = sct.monitors
        if monitor_index >= len(mons):
            print(f"[ERR] MONITOR_INDEX={monitor_index} недоступен; есть 0..{len(mons)-1}")
            return
        mon = mons[monitor_index]
        print(f"[INFO] Захват монитора #{monitor_index}: {mon}")
        print(f"[INFO] CUDA available: {torch.cuda.is_available()}")

        while True:
            if not paused:
                frame = np.array(sct.grab(mon))
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                # ---- Сбор батчей баннеров ----
                banner_batch_imgs: List[np.ndarray] = []
                banner_batch_keys: List[str] = []
                if banner_clf and banner_items:
                    for name, rect in banner_items:
                        roi = crop(bgr, rect)
                        fp = roi_fingerprint(roi)
                        c = banner_cache.get(name)
                        if c and c.fingerprint == fp:
                            continue
                        banner_batch_imgs.append(roi)
                        banner_batch_keys.append(name)

                # ---- Сбор батчей карт (борд + рука героя) ----
                card_batch_imgs: List[np.ndarray] = []
                card_batch_keys: List[str] = []
                if card_clf:
                    for name, rect in board_slots:
                        roi = crop(bgr, rect)
                        fp = roi_fingerprint(roi)
                        c = card_cache.get(name)
                        if c and c.fingerprint == fp:
                            continue
                        card_batch_imgs.append(roi)
                        card_batch_keys.append(name)
                    for name, rect in hand_zones:
                        roi = crop(bgr, rect)
                        fp = roi_fingerprint(roi)
                        c = card_cache.get(name)
                        if c and c.fingerprint == fp:
                            continue
                        card_batch_imgs.append(roi)
                        card_batch_keys.append(name)

                # ---- Сбор батчей дилера ----
                dealer_batch_imgs: List[np.ndarray] = []
                dealer_batch_keys: List[str] = []
                if dealer_clf and dealer_items:
                    for name, rect in dealer_items:
                        roi = crop(bgr, rect)
                        fp = roi_fingerprint(roi)
                        c = dealer_cache.get(name)
                        if c and c.fingerprint == fp:
                            continue
                        dealer_batch_imgs.append(roi)
                        dealer_batch_keys.append(name)

                # ---- Инференс баннеров ----
                if banner_clf and banner_batch_imgs:
                    preds = banner_clf.predict(banner_batch_imgs)
                    for (zone_name, (lbl, conf), roi_img) in zip(banner_batch_keys, preds, banner_batch_imgs):
                        banner_cache[zone_name] = CachedPred(
                            label=lbl, conf=conf, fingerprint=roi_fingerprint(roi_img), ts=time.time()
                        )

                # ---- Инференс карт ----
                if card_clf and card_batch_imgs:
                    preds = card_clf.predict(card_batch_imgs)
                    for (zone_name, (lbl, conf), roi_img) in zip(card_batch_keys, preds, card_batch_imgs):
                        card_cache[zone_name] = CachedPred(
                            label=lbl, conf=conf, fingerprint=roi_fingerprint(roi_img), ts=time.time()
                        )

                # ---- Инференс дилера ----
                if dealer_clf and dealer_batch_imgs:
                    preds = dealer_clf.predict(dealer_batch_imgs)
                    for (zone_name, (lbl, conf), roi_img) in zip(dealer_batch_keys, preds, dealer_batch_imgs):
                        dealer_cache[zone_name] = CachedPred(
                            label=lbl, conf=conf, fingerprint=roi_fingerprint(roi_img), ts=time.time()
                        )

                # ---- Рисуем баннеры ----
                for name, rect in banner_items:
                    pred = banner_cache.get(name)
                    label = f"{name}: {pred.label} ({pred.conf:.2f})" if pred else f"{name}: ..."
                    put_label(bgr, label, (rect[0], rect[1] - 6), (60, 200, 255))
                    cv2.rectangle(bgr, (rect[0], rect[1]), (rect[2], rect[3]), (60, 200, 255), 1)

                # ---- Рисуем карты борда ----
                for name, rect in board_slots:
                    pred = card_cache.get(name)
                    label = f"{name}: {pred.label} ({pred.conf:.2f})" if pred else f"{name}: ..."
                    put_label(bgr, label, (rect[0], rect[1] - 6), (40, 220, 40))
                    cv2.rectangle(bgr, (rect[0], rect[1]), (rect[2], rect[3]), (40, 220, 40), 1)

                # ---- Рисуем карты героя ----
                for name, rect in hand_zones:
                    pred = card_cache.get(name)
                    label = f"{name}: {pred.label} ({pred.conf:.2f})" if pred else f"{name}: ..."
                    put_label(bgr, label, (rect[0], rect[1] - 6), (255, 180, 60))
                    cv2.rectangle(bgr, (rect[0], rect[1]), (rect[2], rect[3]), (255, 180, 60), 1)

                # ---- Рисуем дилера ----
                for name, rect in dealer_items:
                    pred = dealer_cache.get(name)
                    label = f"{name}: {pred.label} ({pred.conf:.2f})" if pred else f"{name}: ..."
                    put_label(bgr, label, (rect[0], rect[1] - 6), (0, 220, 255))
                    cv2.rectangle(bgr, (rect[0], rect[1]), (rect[2], rect[3]), (0, 220, 255), 2)

                # ---- FPS ----
                now = time.time()
                dt = now - last_t
                last_t = now
                fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)
                put_label(bgr, f"FPS: {fps:.1f}", (12, 24), (220, 220, 220))

                disp = cv2.resize(bgr, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
                cv2.imshow("Banners & Cards & Dealer (GPU classify, batched)", disp)

                if delay_s > 0:
                    time.sleep(delay_s)

            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('p'):
                paused = not paused

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
