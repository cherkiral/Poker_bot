# -*- coding: utf-8 -*-
"""
vision/vision_pipeline.py (ИСПРАВЛЕННАЯ ВЕРСИЯ)

Unified Vision Pipeline - интегрирована с существующим config_loader.
Берёт ROI зоны из конфига, гонит их через модели, выдаёт structured данные.
+ ОТЛАДКА БАННЕРОВ
"""

import os
import time
import hashlib
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass

import cv2
import mss
import numpy as np
import torch

try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit("[ERR] Установи ultralytics: pip install ultralytics")

# Импортируем config_loader
try:
    from backend.app.vision.config import config_loader
except ImportError:
    raise SystemExit("[ERR] Не найден config_loader. Проверь путь к backend.app.vision.config")

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if not torch.cuda.is_available():
    print("[WARN] CUDA недоступна, используем CPU (медленнее)")
else:
    torch.backends.cudnn.benchmark = True


@dataclass
class CachedPred:
    """Кэшированное предсказание"""
    label: str
    conf: float
    fingerprint: str
    ts: float


class BatchClassifier:
    """Классификатор на GPU (YOLO)"""

    def __init__(self, model_path: str, imgsz: int = 224, half: bool = True, model_name: str = ""):
        if not model_path or not os.path.exists(model_path):
            raise ValueError(f"Model path не существует: {model_path}")

        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.half = half and torch.cuda.is_available()
        self.model_name = model_name

        # Dummy predict для инициализации
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self.predict([dummy])

        msg = f"[OK] {model_name} модель загружена: {os.path.basename(model_path)}" if model_name else f"[OK] Модель загружена: {os.path.basename(model_path)}"
        print(msg)

    def predict(self, images_bgr: List[np.ndarray]) -> List[Tuple[str, float]]:
        """Батч предсказаний"""
        results = self.model.predict(
            source=images_bgr,
            imgsz=self.imgsz,
            device=DEVICE.index if hasattr(DEVICE, 'index') else 0,
            half=self.half,
            verbose=False
        )

        out: List[Tuple[str, float]] = []
        for r in results:
            if hasattr(r, 'probs') and r.probs is not None:
                probs = r.probs.data.float()
                conf, cls = torch.max(probs, dim=0)
                cls_name = r.names[int(cls)]
                out.append((cls_name, float(conf.item())))
            else:
                out.append(("unknown", 0.0))
        return out


class VisionPipeline:
    """
    Unified Vision Pipeline с использованием config_loader + отладка баннеров.
    """

    def __init__(self, debug_banners: bool = True, debug_freq: int = 30):
        """Инициализация с автоматической загрузкой конфигов"""
        print("[INIT] Загружаю конфиги через config_loader...")

        # Загружаем все конфиги
        self.config = config_loader.load_all_configs()
        print("[OK] Конфиги загружены")

        self.monitor_index = int(self.config.get('MONITOR_INDEX', 1))
        self.debug_banners = debug_banners
        self.debug_freq = debug_freq
        self.frame_count = 0

        # Инициализируем модели
        self.banner_clf = None
        self.card_clf = None
        self.dealer_clf = None
        self.table_clf = None

        # BANNER модель
        banner_model = self.config.get('BANNER_MODEL_PATH')
        if banner_model:
            try:
                self.banner_clf = BatchClassifier(banner_model, imgsz=224, half=True, model_name="BANNER")
            except Exception as e:
                print(f"[WARN] Ошибка загрузки баннер-модели: {e}")

        # CARD модель
        card_model = self.config.get('CARD_MODEL_PATH')
        if card_model:
            try:
                self.card_clf = BatchClassifier(card_model, imgsz=224, half=True, model_name="CARD")
            except Exception as e:
                print(f"[WARN] Ошибка загрузки карт-модели: {e}")

        # DEALER модель
        dealer_model = self.config.get('DEALER_MODEL_PATH')
        if dealer_model:
            try:
                self.dealer_clf = BatchClassifier(dealer_model, imgsz=96, half=True, model_name="DEALER")
            except Exception as e:
                print(f"[WARN] Ошибка загрузки дилер-модели: {e}")

        # TABLE модель (если есть)
        table_model = self.config.get('TABLE_MODEL_PATH')
        if table_model:
            try:
                self.table_clf = BatchClassifier(table_model, imgsz=640, half=True, model_name="TABLE")
            except Exception as e:
                print(f"[WARN] Ошибка загрузки table-модели: {e}")

        # Парсим зоны из конфига
        self.banner_zones = self._parse_zones(self.config.get('BANNER_ZONES', []))
        self.board_slots = self._parse_zones(self.config.get('BOARD_SLOTS', []))
        self.hand_zones = self._parse_zones(self.config.get('HAND_ZONES', []))
        self.dealer_zones = self._parse_zones_dealer(self.config.get('DEALER_ZONES', []))

        print(f"[OK] Зоны загружены: "
              f"banners={len(self.banner_zones)}, "
              f"board={len(self.board_slots)}, "
              f"hand={len(self.hand_zones)}, "
              f"dealer={len(self.dealer_zones)}")

        if self.debug_banners and self.banner_zones:
            print(f"\n[DEBUG] Детали баннеров:")
            for name, rect in self.banner_zones:
                print(f"  {name}: {rect}")
            print()

        # Кэши
        self.banner_cache: Dict[str, CachedPred] = {}
        self.card_cache: Dict[str, CachedPred] = {}
        self.dealer_cache: Dict[str, CachedPred] = {}

    def _parse_zones(self, zones_data) -> List[Tuple[str, Tuple[int, int, int, int]]]:
        """Парсить зоны в список (name, (x1, y1, x2, y2))"""
        zones = []

        if isinstance(zones_data, list):
            for i, zone in enumerate(zones_data, 1):
                if isinstance(zone, (list, tuple)) and len(zone) == 4:
                    zones.append((f"zone_{i}", tuple(map(int, zone))))
                elif isinstance(zone, dict):
                    name = zone.get('name', f"zone_{i}")
                    if 'rect' in zone:
                        rect = zone['rect']
                    elif all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
                        rect = (zone['x1'], zone['y1'], zone['x2'], zone['y2'])
                    else:
                        continue
                    zones.append((name, tuple(map(int, rect))))

        elif isinstance(zones_data, dict):
            if 'slots' in zones_data:
                return self._parse_zones(zones_data['slots'])
            elif 'zones' in zones_data:
                return self._parse_zones(zones_data['zones'])
            else:
                for key, value in zones_data.items():
                    if isinstance(value, (list, tuple)) and len(value) == 4:
                        zones.append((key, tuple(map(int, value))))

        return zones

    def _parse_zones_dealer(self, zones_data) -> List[Tuple[str, Tuple[int, int, int, int]]]:
        """Парсить дилерские зоны (могут быть в специальном формате)"""
        zones = []

        if isinstance(zones_data, list):
            for zone in zones_data:
                if isinstance(zone, dict):
                    if all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
                        name = zone.get('zone', zone.get('name', 'dealer'))
                        rect = (int(zone['x1']), int(zone['y1']), int(zone['x2']), int(zone['y2']))
                        zones.append((name, rect))

        elif isinstance(zones_data, dict):
            if 'dealer_positions' in zones_data:
                return self._parse_zones_dealer(zones_data['dealer_positions'])
            else:
                for key, value in zones_data.items():
                    if isinstance(value, (list, tuple)) and len(value) == 4:
                        zones.append((key, tuple(map(int, value))))

        return zones

    def _crop(self, bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
        """Обрезать ROI"""
        x1, y1, x2, y2 = map(int, rect)
        H, W = bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        return bgr[y1:y2, x1:x2].copy()

    def _fingerprint(self, img: np.ndarray) -> str:
        """Хеш ROI для кэширования"""
        if img.size == 0:
            return "empty"
        small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        return hashlib.md5(small.tobytes()).hexdigest()

    def capture_frame(self) -> Optional[np.ndarray]:
        """Захватить кадр с экрана"""
        try:
            with mss.mss() as sct:
                mons = sct.monitors
                if self.monitor_index >= len(mons):
                    print(f"[ERR] MONITOR_INDEX={self.monitor_index} недоступен")
                    return None
                mon = mons[self.monitor_index]
                frame = np.array(sct.grab(mon))
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                return bgr
        except Exception as e:
            print(f"[ERR] Ошибка захвата кадра: {e}")
            return None

    def process_frame(self, bgr: np.ndarray) -> Dict[str, Any]:
        """
        Обработать кадр: распознать баннеры, карты, дилера.
        Вернуть структурированные данные.
        """
        self.frame_count += 1

        result = {
            'players': {},
            'board': {'cards': [], 'pot': 0.0},
            'dealer': {},
            'timestamp': time.time()
        }

        # --- Обработка баннеров (игроки) - распознаём если изменились ---
        if self.banner_clf and self.banner_zones:
            banner_batch = []
            banner_batch_keys = []

            for name, rect in self.banner_zones:
                roi = self._crop(bgr, rect)
                fp = self._fingerprint(roi)

                cached = self.banner_cache.get(name)

                # Если баннера нет в кэше ИЛИ он изменился - распознаём
                need_recognition = cached is None or cached.fingerprint != fp

                if need_recognition:
                    banner_batch.append(roi)
                    banner_batch_keys.append((name, rect))

            # Распознаём только изменённые баннеры
            if banner_batch:
                preds = self.banner_clf.predict(banner_batch)
                for (name, rect), (label, conf) in zip(banner_batch_keys, preds):
                    roi = self._crop(bgr, rect)
                    self.banner_cache[name] = CachedPred(
                        label=label, conf=conf,
                        fingerprint=self._fingerprint(roi), ts=time.time()
                    )

        # Выстраиваем игроков из кэша баннеров
        for name, pred in self.banner_cache.items():
            player_id = name
            result['players'][player_id] = {
                'position': 'unknown',
                'stack': 0.0,
                'name': name,
                'label': pred.label,
                'confidence': pred.conf
            }

        # --- Обработка карт борда (с кэшем) ---
        if self.card_clf and self.board_slots:
            card_batch = []
            card_batch_keys = []

            for name, rect in self.board_slots:
                roi = self._crop(bgr, rect)
                fp = self._fingerprint(roi)

                cached = self.card_cache.get(name)
                if cached and cached.fingerprint == fp:
                    continue

                card_batch.append(roi)
                card_batch_keys.append(name)

            if card_batch:
                preds = self.card_clf.predict(card_batch)
                for name, (label, conf) in zip(card_batch_keys, preds):
                    idx = [n for n, r in self.board_slots].index(name)
                    roi = self._crop(bgr, self.board_slots[idx][1])
                    self.card_cache[name] = CachedPred(
                        label=label, conf=conf,
                        fingerprint=self._fingerprint(roi), ts=time.time()
                    )

            # Собираем карты борда
            board_cards = []
            for name, pred in self.card_cache.items():
                if any(name == bn for bn, _ in self.board_slots):
                    board_cards.append(pred.label)
            result['board']['cards'] = board_cards

        # --- Обработка дилера (с кэшем) ---
        if self.dealer_clf and self.dealer_zones:
            dealer_batch = []
            dealer_batch_keys = []

            for name, rect in self.dealer_zones:
                roi = self._crop(bgr, rect)
                fp = self._fingerprint(roi)

                cached = self.dealer_cache.get(name)
                if cached and cached.fingerprint == fp:
                    continue

                dealer_batch.append(roi)
                dealer_batch_keys.append(name)

            if dealer_batch:
                preds = self.dealer_clf.predict(dealer_batch)
                for name, (label, conf) in zip(dealer_batch_keys, preds):
                    result['dealer'][name] = {'value': label, 'confidence': conf}

        return result

    def get_config(self) -> Dict[str, Any]:
        """Получить полный конфиг"""
        return self.config
