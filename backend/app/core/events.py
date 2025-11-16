# -*- coding: utf-8 -*-
"""
core/events.py

Система событий. События генерируются на основе изменений состояния.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from enum import Enum
import time
from abc import ABC, abstractmethod


class EventType(str, Enum):
    """Типы событий в покере"""
    # Игровые события
    PLAYER_BET = "player_bet"
    PLAYER_FOLD = "player_fold"
    PLAYER_CALL = "player_call"
    PLAYER_CHECK = "player_check"
    PLAYER_RAISE = "player_raise"
    PLAYER_ALL_IN = "player_all_in"

    # События доски
    FLOP_DEALT = "flop_dealt"
    TURN_DEALT = "turn_dealt"
    RIVER_DEALT = "river_dealt"
    SHOWDOWN = "showdown"

    # События раунда
    NEW_HAND = "new_hand"
    HAND_ENDED = "hand_ended"
    PHASE_CHANGED = "phase_changed"

    # События игроков
    PLAYER_JOINED = "player_joined"
    PLAYER_LEFT = "player_left"
    STACK_CHANGED = "stack_changed"

    # События стола
    BLINDS_POSTED = "blinds_posted"
    POT_CHANGED = "pot_changed"
    DEALER_MOVED = "dealer_moved"

    # Системные события
    VISION_UPDATE = "vision_update"
    STATE_SNAPSHOT = "state_snapshot"


@dataclass
class Event:
    """Базовое событие"""
    event_type: EventType
    timestamp: float = field(default_factory=time.time)
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            'event_type': self.event_type.value,
            'timestamp': self.timestamp,
            'data': self.data
        }


class EventSubscriber(ABC):
    """Абстрактный подписчик на события"""

    @abstractmethod
    def on_event(self, event: Event):
        """Вызывается когда происходит событие"""
        pass


class EventBus:
    """
    Простая система pub-sub для событий.
    Все события проходят через этот bus.
    """

    def __init__(self):
        self.subscribers: Dict[EventType, List[Callable]] = {}
        self.event_history: List[Event] = []
        self.max_history = 1000

    def subscribe(self, event_type: EventType, callback: Callable):
        """Подписаться на тип события"""
        if event_type not in self.subscribers:
            self.subscribers[event_type] = []
        self.subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: EventType, callback: Callable):
        """Отписаться от события"""
        if event_type in self.subscribers:
            self.subscribers[event_type].remove(callback)

    def subscribe_to_all(self, callback: Callable):
        """Подписаться на все события"""
        if EventType.STATE_SNAPSHOT not in self.subscribers:
            self.subscribers[EventType.STATE_SNAPSHOT] = []
        # Подписываем на все типы
        for event_type in EventType:
            self.subscribe(event_type, callback)

    def emit(self, event: Event):
        """Опубликовать событие"""
        # Сохраняем в историю
        self.event_history.append(event)
        if len(self.event_history) > self.max_history:
            self.event_history.pop(0)

        # Уведомляем подписчиков этого типа
        if event.event_type in self.subscribers:
            for callback in self.subscribers[event.event_type]:
                try:
                    callback(event)
                except Exception as e:
                    print(f"[ERR] Ошибка при вызове callback для {event.event_type}: {e}")

    def emit_custom(self, event_type: EventType, data: Dict[str, Any]):
        """Удобный метод для создания и публикации события"""
        event = Event(event_type=event_type, data=data)
        self.emit(event)

    def get_recent_events(self, event_type: Optional[EventType] = None, count: int = 10) -> List[Event]:
        """Получить последние N событий (опционально по типу)"""
        if event_type is None:
            return self.event_history[-count:]
        return [e for e in self.event_history if e.event_type == event_type][-count:]
