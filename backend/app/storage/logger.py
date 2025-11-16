# -*- coding: utf-8 -*-
"""
storage/logger.py

Логирование событий и снимков состояния в JSON.
Позволяет сохранять полную историю игровой сессии.
"""

import json
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from backend.app.core.events import Event, EventType


class JSONLogger:
    """
    Логирование всех событий и состояний в JSON файлы.
    
    Структура:
    - events.jsonl (каждое событие на новой строке)
    - states/ (папка со снимками состояния)
    """
    
    def __init__(self, session_dir: str = "poker_sessions"):
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(exist_ok=True)
        
        # Создаём папку для текущей сессии
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_session = self.session_dir / f"session_{timestamp}"
        self.current_session.mkdir(exist_ok=True)
        
        # Файл для логирования событий
        self.events_file = self.current_session / "events.jsonl"
        
        # Папка для снимков состояния
        self.states_dir = self.current_session / "states"
        self.states_dir.mkdir(exist_ok=True)
        
        self.event_count = 0
        self.state_count = 0
        
        print(f"[LOG] Новая сессия создана: {self.current_session}")
    
    def log_event(self, event: Event):
        """Логировать событие в JSONL формат"""
        event_dict = event.to_dict()
        
        with open(self.events_file, 'a', encoding='utf-8') as f:
            json.dump(event_dict, f, ensure_ascii=False)
            f.write('\n')
        
        self.event_count += 1
    
    def log_state_snapshot(self, state_dict: Dict[str, Any]):
        """Логировать снимок состояния"""
        filename = self.states_dir / f"state_{self.state_count:06d}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(state_dict, f, ensure_ascii=False, indent=2)
        
        self.state_count += 1
    
    def get_session_path(self) -> str:
        """Получить путь к текущей сессии"""
        return str(self.current_session)
    
    def get_stats(self) -> Dict[str, int]:
        """Получить статистику логирования"""
        return {
            'events_logged': self.event_count,
            'states_logged': self.state_count
        }


class EventLogger:
    """
    Подписчик на EventBus, который логирует все события.
    
    Использование:
    logger = EventLogger(json_logger)
    event_bus.subscribe_to_all(logger.on_event)
    """
    
    def __init__(self, json_logger: JSONLogger):
        self.json_logger = json_logger
    
    def on_event(self, event: Event):
        """Вызывается для каждого события"""
        self.json_logger.log_event(event)
        
        # Логируем в консоль для важные события
        if event.event_type in (
            EventType.PLAYER_BET, EventType.PLAYER_FOLD, EventType.PLAYER_RAISE,
            EventType.FLOP_DEALT, EventType.TURN_DEALT, EventType.RIVER_DEALT,
            EventType.NEW_HAND, EventType.PHASE_CHANGED
        ):
            timestamp = datetime.fromtimestamp(event.timestamp).strftime("%H:%M:%S.%f")[:-3]
            print(f"[{timestamp}] {event.event_type.value}: {event.data}")


class StateSnapshotLogger:
    """
    Подписчик на STATE_SNAPSHOT события, который логирует снимки состояния.
    
    Использование:
    state_logger = StateSnapshotLogger(json_logger)
    event_bus.subscribe(EventType.STATE_SNAPSHOT, state_logger.on_state)
    """
    
    def __init__(self, json_logger: JSONLogger):
        self.json_logger = json_logger
    
    def on_state(self, event: Event):
        """Вызывается когда публикуется STATE_SNAPSHOT"""
        if 'state' in event.data:
            self.json_logger.log_state_snapshot(event.data['state'])


class AnalyticsCollector:
    """
    Сборщик аналитики по игре.
    Подсчитывает статистику во время сессии.
    """
    
    def __init__(self):
        self.stats = {
            'hands_played': 0,
            'folds': 0,
            'calls': 0,
            'bets': 0,
            'raises': 0,
            'all_ins': 0,
            'total_pot_contributions': 0.0,
            'max_pot': 0.0,
            'avg_pot': 0.0,
            'phase_distribution': {
                'preflop': 0,
                'flop': 0,
                'turn': 0,
                'river': 0,
                'showdown': 0
            }
        }
    
    def on_event(self, event: Event):
        """Обновить статистику на основе события"""
        data = event.data
        
        if event.event_type == EventType.NEW_HAND:
            self.stats['hands_played'] += 1
        
        elif event.event_type == EventType.PLAYER_FOLD:
            self.stats['folds'] += 1
        
        elif event.event_type == EventType.PLAYER_CALL:
            self.stats['calls'] += 1
        
        elif event.event_type == EventType.PLAYER_BET:
            self.stats['bets'] += 1
            self.stats['total_pot_contributions'] += data.get('amount', 0.0)
        
        elif event.event_type == EventType.PLAYER_RAISE:
            self.stats['raises'] += 1
            self.stats['total_pot_contributions'] += data.get('amount', 0.0)
        
        elif event.event_type == EventType.PLAYER_ALL_IN:
            self.stats['all_ins'] += 1
        
        elif event.event_type == EventType.POT_CHANGED:
            pot_size = data.get('pot_size', 0.0)
            self.stats['max_pot'] = max(self.stats['max_pot'], pot_size)
        
        elif event.event_type == EventType.PHASE_CHANGED:
            new_phase = data.get('new_phase', '')
            if new_phase in self.stats['phase_distribution']:
                self.stats['phase_distribution'][new_phase] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Получить текущую статистику"""
        return self.stats
    
    def print_stats(self):
        """Вывести статистику в консоль"""
        print("\n" + "="*50)
        print("АНАЛИТИКА СЕССИИ")
        print("="*50)
        print(f"Раздач сыграно: {self.stats['hands_played']}")
        print(f"Фолдов: {self.stats['folds']}")
        print(f"Коллов: {self.stats['calls']}")
        print(f"Бетов: {self.stats['bets']}")
        print(f"Рейзов: {self.stats['raises']}")
        print(f"Все-ин: {self.stats['all_ins']}")
        print(f"Макс банк: {self.stats['max_pot']:.2f}")
        print(f"Всего вложено: {self.stats['total_pot_contributions']:.2f}")
        print("\nРаспределение по фазам:")
        for phase, count in self.stats['phase_distribution'].items():
            print(f"  {phase}: {count}")
        print("="*50)
