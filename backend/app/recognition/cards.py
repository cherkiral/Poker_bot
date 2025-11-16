# -*- coding: utf-8 -*-
"""
cards.py - Распознавание карт hero с батчингом и кэшем
"""

from typing import List, Optional, Dict, Tuple, Any
import numpy as np
import cv2
import hashlib
import time
import torch
import os
from collections import OrderedDict

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class CachedPred:
    """Кэшированное предсказание"""

    def __init__(self, label: str, conf: float, fingerprint: str):
        self.label = label
        self.conf = conf
        self.fingerprint = fingerprint
        self.ts = time.time()


class CardRecognizer:
    """Распознаватель карт hero с GPU батчингом"""

    def __init__(self, vision_pipeline: Any, config: Dict):
        """Инициализация"""
        self.vision_pipeline = vision_pipeline
        self.config = config

        # Кэш отпечатков
        self.card_cache: Dict[str, CachedPred] = OrderedDict()

        # **КЛЮЧЕВОЙ МОМЕНТ: ЗАГРУЖАЕМ МОДЕЛЬ ПРАВИЛЬНО**
        self.card_model = None

        # Сначала пробуем из vision_pipeline
        if hasattr(vision_pipeline, 'card_classifier') and vision_pipeline.card_classifier:
            self.card_model = vision_pipeline.card_classifier
            print("[OK] card_model от vision_pipeline")
        else:
            # Если нет - загружаем сами из пути в config
            card_model_path = config.get('CARD_MODEL_PATH')
            if card_model_path and isinstance(card_model_path, str):
                if os.path.exists(card_model_path):
                    try:
                        self.card_model = YOLO(card_model_path)
                        print(f"[OK] YOLO card_model загружена из: {card_model_path}")
                    except Exception as e:
                        print(f"[ERR] Не смог загрузить YOLO: {e}")
                else:
                    print(f"[ERR] Путь не существует: {card_model_path}")
            else:
                print(f"[ERR] CARD_MODEL_PATH не найден или пустой")

        print(f"[DEBUG] self.card_model = {self.card_model}")

    def crop(self, bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
        """Обрезать ROI"""
        x1, y1, x2, y2 = map(int, rect)
        H, W = bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return bgr[0:1, 0:1].copy()
        return bgr[y1:y2, x1:x2].copy()

    def roi_fingerprint(self, img: np.ndarray) -> str:
        """Создаёт отпечаток ROI для кэша"""
        if img.size == 0:
            return "empty"
        small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
        return hashlib.md5(small.tobytes()).hexdigest()

    def predict_batch(self, images_bgr: List[np.ndarray]) -> List[Tuple[str, float]]:
        """Батч-предсказание карт на GPU"""
        if not images_bgr or not self.card_model:
            print(f"[PREDICT] Нет изображений или модели!")
            return [("unknown", 0.0)] * len(images_bgr)

        try:
            DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
            results = self.card_model.predict(
                source=images_bgr,
                imgsz=224,
                device=DEVICE.index if hasattr(DEVICE, "index") else 0,
                verbose=False,
                half=torch.cuda.is_available()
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
        except Exception as e:
            print(f"[WARN] Ошибка batch predict: {e}")
            import traceback
            traceback.print_exc()
            return [("unknown", 0.0)] * len(images_bgr)

    def recognize_hero_cards(self, frame: np.ndarray) -> List[str]:
        """Распознаёт карты hero"""
        try:
            hand_zones_config = self.config.get('HAND_ZONES', [])

            if not hand_zones_config:
                return []

            hand_zones: List[Tuple[str, Tuple[int, int, int, int]]] = []

            if isinstance(hand_zones_config, list):
                for i, zone in enumerate(hand_zones_config):
                    if isinstance(zone, dict):
                        label = zone.get('label', f'hand_{i}')
                        x1 = int(zone['x1'])
                        y1 = int(zone['y1'])
                        x2 = int(zone['x2'])
                        y2 = int(zone['y2'])
                        hand_zones.append((label, (x1, y1, x2, y2)))

            if not hand_zones:
                return []

            # --- СБОР БАТЧА ---
            card_batch_imgs: List[np.ndarray] = []
            card_batch_keys: List[str] = []
            zone_rois: Dict[str, np.ndarray] = {}  # **Для скриншотов**

            for name, rect in hand_zones:
                roi = self.crop(frame, rect)
                zone_rois[name] = roi.copy()  # **Сохраняем для скриншота**

                fp = self.roi_fingerprint(roi)
                c = self.card_cache.get(name)
                if c and c.fingerprint == fp:
                    continue

                card_batch_imgs.append(roi)
                card_batch_keys.append(name)

            # **СОХРАНЯЕМ СКРИНШОТЫ ЗОН**
            os.makedirs("hero_zones_debug", exist_ok=True)
            for name, roi in zone_rois.items():
                cv2.imwrite(f"hero_zones_debug/{name}_{time.time():.0f}.png", roi)
            print(f"[SCREENSHOT] Сохранены зоны в hero_zones_debug/")

            # --- ИНФЕРЕНС ---
            if card_batch_imgs:
                print(f"[PREDICT] Запускаю predict_batch с {len(card_batch_imgs)} изображениями")
                preds = self.predict_batch(card_batch_imgs)
                print(f"[PREDICT] Результаты: {preds}")

                for (zone_name, (lbl, conf), roi_img) in zip(card_batch_keys, preds, card_batch_imgs):
                    self.card_cache[zone_name] = CachedPred(
                        label=lbl, conf=conf, fingerprint=self.roi_fingerprint(roi_img)
                    )

            # --- ВОЗВРАЩАЕМ КАРТЫ ---
            cards = []
            for name, rect in hand_zones:
                pred = self.card_cache.get(name)
                if pred:
                    cards.append(pred.label)

            return cards[:2]

        except Exception as e:
            print(f"[WARN] Ошибка распознавания hero карт: {e}")
            import traceback
            traceback.print_exc()
            return []

    def clear_cache(self):
        """Очищает кэш"""
        self.card_cache.clear()
