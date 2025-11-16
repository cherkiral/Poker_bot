# -*- coding: utf-8 -*-
"""
stacks.py - Распознавание и управление стеками
"""

from typing import Dict, Optional, Tuple, List
import numpy as np

from backend.app.recognition.ocr import OCRReader
from backend.app.utils.parsers import parse_number


class StackManager:
    """Менеджер стеков игроков"""

    def __init__(self, ocr_reader: OCRReader, config: Dict):
        """Инициализация"""
        self.ocr_reader = ocr_reader
        self.config = config
        self.player_stacks = {}

    def crop(self, bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
        """Обрезать ROI"""
        x1, y1, x2, y2 = rect
        H, W = bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return bgr[0:1, 0:1].copy()
        return bgr[y1:y2, x1:x2].copy()

    def read_stack_value(self, frame: np.ndarray, stack_coords: Tuple[int, int, int, int]) -> Optional[float]:
        """Читает значение стека из ROI"""
        roi = self.crop(frame, stack_coords)
        return self.ocr_reader.read_number(roi)

    def initialize_stacks(self, frame: np.ndarray) -> Dict[str, float]:
        """Инициализирует стеки всех игроков в начале раздачи"""
        from collections import Counter

        players_cfg_list = self.config.get('PLAYERS_CFG', [])
        player_order = self.config.get('PLAYER_ORDER', [])
        stacks = {}

        for idx, player_id in enumerate(player_order):
            if idx < len(players_cfg_list):
                player_cfg = players_cfg_list[idx]
                if 'stack' in player_cfg:
                    stack_values = []
                    for _ in range(3):
                        stack_val = self.read_stack_value(frame, tuple(map(int, player_cfg['stack'])))
                        if stack_val is not None and stack_val > 0:
                            stack_values.append(stack_val)

                    if stack_values:
                        counter = Counter(stack_values)
                        most_common = counter.most_common(1)
                        stack = most_common[0][0] if most_common else None
                        if stack:
                            stacks[player_id] = stack
                            print(f"  {player_id}: {stack:.2f}")

        self.player_stacks = stacks
        return stacks

    def update_from_bet(self, player_id: str, bet_value: Optional[float]):
        """Обновляет стек после ставки"""
        if player_id in self.player_stacks and bet_value is not None and bet_value > 0:
            self.player_stacks[player_id] -= bet_value

    def get_stack(self, player_id: str) -> Optional[float]:
        """Получить текущий стек"""
        return self.player_stacks.get(player_id)
