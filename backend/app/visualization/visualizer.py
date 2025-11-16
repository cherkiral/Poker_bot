# -*- coding: utf-8 -*-
"""
visualizer.py - Визуализация действий и рекомендаций на экране
"""

from typing import Optional, Dict, Tuple
import cv2
import numpy as np


class GameVisualizer:
    """Визуализирует действия и рекомендации на видео"""

    def __init__(self, frame_width: int = 1920, frame_height: int = 1080):
        """Инициализация"""
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.thickness = 2

        # Цвета (BGR)
        self.colors = {
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'green': (0, 255, 0),
            'red': (0, 0, 255),
            'blue': (255, 0, 0),
            'yellow': (0, 255, 255),
            'cyan': (255, 255, 0),
            'magenta': (255, 0, 255),
        }

        # Рекомендации моделей - цветная кодировка
        self.action_colors = {
            'FOLD': self.colors['red'],
            'CHECK': self.colors['cyan'],
            'CALL': self.colors['yellow'],
            'BET': self.colors['green'],
            'RAISE': self.colors['magenta'],
            'ALLIN': self.colors['red'],
            'WIN': self.colors['green'],
        }

        # История действий (последние 10)
        self.action_history = []
        self.max_history = 10

    def add_action(self, player_id: str, action: str, confidence: float,
                   bet: Optional[float] = None, model_action: Optional[str] = None):
        """Добавляет действие в историю"""
        entry = {
            'player_id': player_id,
            'action': action,
            'confidence': confidence,
            'bet': bet,
            'model_action': model_action
        }
        self.action_history.append(entry)
        if len(self.action_history) > self.max_history:
            self.action_history.pop(0)

    def draw_action_panel(self, frame: np.ndarray, x: int = 20, y: int = 20) -> np.ndarray:
        """Рисует панель с последними действиями"""
        # 背景 панели
        panel_height = 40 + len(self.action_history) * 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + 600, y + panel_height),
                      (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Заголовок
        cv2.putText(frame, "RECENT ACTIONS", (x + 10, y + 30),
                    self.font, 0.8, self.colors['cyan'], 2)

        # История
        for idx, entry in enumerate(self.action_history):
            text_y = y + 60 + idx * 30

            # Основное действие
            action_color = self.action_colors.get(entry['action'], self.colors['white'])
            action_text = f"{entry['player_id']}: {entry['action']} ({entry['confidence']:.2f})"

            if entry['bet']:
                action_text += f" bet:{entry['bet']:.2f}"

            cv2.putText(frame, action_text, (x + 10, text_y),
                        self.font, self.font_scale, action_color, self.thickness)

            # Рекомендация модели
            if entry['model_action']:
                model_color = self.action_colors.get(entry['model_action'], self.colors['white'])
                model_text = f"→ {entry['model_action']}"
                cv2.putText(frame, model_text, (x + 350, text_y),
                            self.font, self.font_scale, model_color, 2)

        return frame

    def draw_recommendation_panel(self, frame: np.ndarray,
                                  hero_cards: Optional[list] = None,
                                  hero_position: Optional[str] = None,
                                  recommendation: Optional[Dict] = None,
                                  board_cards: Optional[list] = None,
                                  x: int = 20, y: int = 350) -> np.ndarray:
        """Рисует панель с рекомендацией для hero"""

        # Фон
        panel_height = 180
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + 600, y + panel_height),
                      (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)

        # Заголовок
        cv2.putText(frame, "HERO RECOMMENDATION", (x + 10, y + 30),
                    self.font, 0.8, self.colors['cyan'], 2)

        current_y = y + 60

        # Карты hero
        if hero_cards:
            cards_text = f"Cards: {' '.join(hero_cards)}"
            cv2.putText(frame, cards_text, (x + 10, current_y),
                        self.font, self.font_scale, self.colors['white'], self.thickness)
            current_y += 30

        # Позиция
        if hero_position:
            pos_text = f"Position: {hero_position}"
            cv2.putText(frame, pos_text, (x + 10, current_y),
                        self.font, self.font_scale, self.colors['yellow'], self.thickness)
            current_y += 30

        # Борд
        if board_cards and any(c not in ['not_card'] for c in board_cards):
            board_text = f"Board: {' '.join([c for c in board_cards if c != 'not_card'])}"
            cv2.putText(frame, board_text, (x + 10, current_y),
                        self.font, self.font_scale, self.colors['white'], self.thickness)
            current_y += 30

        # Рекомендация
        if recommendation:
            action = recommendation.get('action', 'N/A')
            hand_strength = recommendation.get('hand_strength', 'N/A')

            action_color = self.action_colors.get(action, self.colors['white'])

            rec_text = f"ACTION: {action}"
            cv2.putText(frame, rec_text, (x + 10, current_y),
                        self.font, 0.8, action_color, 3)

            strength_text = f"Hand Strength: {hand_strength}"
            cv2.putText(frame, strength_text, (x + 10, current_y + 35),
                        self.font, self.font_scale, self.colors['white'], self.thickness)

        return frame

    def draw_stats_panel(self, frame: np.ndarray,
                         player_stacks: Optional[Dict] = None,
                         fps: float = 0.0,
                         x: int = 1300, y: int = 20) -> np.ndarray:
        """Рисует панель статистики"""

        # Фон
        panel_height = 50 + (len(player_stacks) if player_stacks else 0) * 25
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + 600, y + panel_height),
                      (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Заголовок
        cv2.putText(frame, f"STACKS | FPS: {fps:.1f}", (x + 10, y + 30),
                    self.font, 0.8, self.colors['cyan'], 2)

        # Стеки
        if player_stacks:
            current_y = y + 60
            for player_id, stack in sorted(player_stacks.items()):
                stack_text = f"{player_id}: ${stack:.2f}"

                # Выделяем hero
                color = self.colors['yellow'] if player_id == 'hero' else self.colors['white']

                cv2.putText(frame, stack_text, (x + 10, current_y),
                            self.font, 0.6, color, 1)
                current_y += 25

        return frame

    def draw_full_visualization(self, frame: np.ndarray,
                                hero_cards: Optional[list] = None,
                                hero_position: Optional[str] = None,
                                hero_recommendation: Optional[Dict] = None,
                                player_stacks: Optional[Dict] = None,
                                board_cards: Optional[list] = None,
                                fps: float = 0.0) -> np.ndarray:
        """Рисует полную визуализацию"""

        # Действия (слева сверху)
        frame = self.draw_action_panel(frame, x=20, y=20)

        # Рекомендация hero (слева)
        frame = self.draw_recommendation_panel(frame, hero_cards, hero_position,
                                               hero_recommendation, board_cards,
                                               x=20, y=350)

        # Статистика (справа)
        frame = self.draw_stats_panel(frame, player_stacks, fps,
                                      x=1300, y=20)

        return frame


class DisplayManager:
    """Менеджер отображения видео с визуализацией"""

    def __init__(self, window_name: str = "Poker Bot"):
        """Инициализация"""
        self.window_name = window_name
        self.visualizer = GameVisualizer()
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1920, 1080)

    def display_frame(self, frame: np.ndarray,
                      hero_cards: Optional[list] = None,
                      hero_position: Optional[str] = None,
                      hero_recommendation: Optional[Dict] = None,
                      player_stacks: Optional[Dict] = None,
                      board_cards: Optional[list] = None,
                      fps: float = 0.0) -> bool:
        """Отображает кадр с визуализацией"""

        # Добавляем визуализацию
        frame = self.visualizer.draw_full_visualization(
            frame,
            hero_cards=hero_cards,
            hero_position=hero_position,
            hero_recommendation=hero_recommendation,
            player_stacks=player_stacks,
            board_cards=board_cards,
            fps=fps
        )

        # Показываем кадр
        cv2.imshow(self.window_name, frame)

        # ESC для выхода
        key = cv2.waitKey(1) & 0xFF
        return key != 27

    def add_action(self, player_id: str, action: str, confidence: float,
                   bet: Optional[float] = None, model_action: Optional[str] = None):
        """Добавляет действие в историю"""
        self.visualizer.add_action(player_id, action, confidence, bet, model_action)

    def close(self):
        """Закрывает окно"""
        cv2.destroyAllWindows()
