# -*- coding: utf-8 -*-
"""
actions.py - Обработка действий игроков
"""

from typing import Dict, Optional, List, Tuple, Any
from collections import Counter
import time
import numpy as np

from backend.app.core.events import EventBus, EventType
from backend.app.recognition.ocr import OCRReader


class ActionProcessor:
    """Обработчик действий игроков"""

    def __init__(self, ocr_reader: OCRReader, event_bus: EventBus, config: Dict):
        """Инициализация"""
        self.ocr_reader = ocr_reader
        self.event_bus = event_bus
        self.config = config
        self.pending_bets = {}
        self.bet_frames_to_read = 5
        self.no_bet_actions = {'CHECK', 'FOLD', 'CALL'}

    def crop(self, bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
        """Обрезать ROI"""
        x1, y1, x2, y2 = rect
        H, W = bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return bgr[0:1, 0:1].copy()
        return bgr[y1:y2, x1:x2].copy()

    def read_bet_value(self, frame: np.ndarray, bet_coords: Tuple[int, int, int, int]) -> Optional[float]:
        """Читает ставку из ROI"""
        roi = self.crop(frame, bet_coords)
        return self.ocr_reader.read_number(roi)

    def get_most_common_value(self, values: list) -> Optional[float]:
        """Получает наиболее частое значение"""
        if not values:
            return None
        counter = Counter(values)
        most_common = counter.most_common(1)
        return most_common[0][0] if most_common else None

    def add_action_with_bet(self, player_id: str, action: str, confidence: float,
                            player_info: str):
        """Добавляет действие со ставкой в очередь"""
        self.pending_bets[player_id] = {
            'action': action,
            'info': player_info,
            'confidence': confidence,
            'bets': [],
            'frames': 0,
            'timestamp': time.time()
        }

    def process_pending_bets(self, frame: np.ndarray, current_phase: str) -> List[str]:
        """Обрабатывает очередь ставок, возвращает завершённые"""
        finished = []

        for player_id, bet_info in list(self.pending_bets.items()):
            players_cfg_list = self.config.get('PLAYERS_CFG', [])
            player_order = self.config.get('PLAYER_ORDER', [])

            try:
                idx = player_order.index(player_id)
                player_cfg = players_cfg_list[idx]
            except (ValueError, IndexError):
                finished.append(player_id)
                continue

            # Читаем ставку
            if player_cfg and 'bet' in player_cfg:
                bet_val = self.read_bet_value(frame, tuple(map(int, player_cfg['bet'])))
                if bet_val is not None:
                    bet_info['bets'].append(bet_val)

            bet_info['frames'] += 1

            # Завершаем если собрали достаточно данных или прошло время
            if bet_info['frames'] >= self.bet_frames_to_read or (time.time() - bet_info['timestamp']) > 2.0:
                bet_value = self.get_most_common_value(bet_info['bets'])

                print(
                    f"[{time.strftime('%H:%M:%S')}] ACTION: {player_id} -> {bet_info['action']} ({bet_info['confidence']:.3f})")
                if bet_info['info']:
                    print(f"  Info: {bet_info['info']}")
                if bet_value is not None:
                    print(f"  Bet: {bet_value:.2f}")

                self.event_bus.emit_custom(EventType.PLAYER_BET, {
                    'player_id': player_id,
                    'action': bet_info['action'],
                    'confidence': bet_info['confidence'],
                    'bet': bet_value,
                    'player_info': bet_info['info'],
                })

                finished.append(player_id)

        for player_id in finished:
            del self.pending_bets[player_id]

        return finished

    def emit_action_without_bet(self, player_id: str, action: str, confidence: float,
                                player_info: str):
        """Логирует действие без ставки (CHECK, FOLD, CALL)"""
        print(f"[{time.strftime('%H:%M:%S')}] ACTION: {player_id} -> {action} ({confidence:.3f})")
        if player_info:
            print(f"  Info: {player_info}")

        self.event_bus.emit_custom(EventType.PLAYER_BET, {
            'player_id': player_id,
            'action': action,
            'confidence': confidence,
            'bet': None,
            'player_info': player_info,
        })
