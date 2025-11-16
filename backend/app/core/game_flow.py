# -*- coding: utf-8 -*-
"""
core/game_flow.py

Логика переходов между фазами игры.
Отслеживает, находимся ли мы в preflop/flop/turn/river/showdown.
"""

from typing import Optional
from backend.app.core.state import GamePhase, GameTable, Card, PlayerStatus
from backend.app.core.events import EventBus, EventType


class GameFlowEngine:
    """
    Движок для управления фазами игры.
    Автоматически детектирует переходы между фазами на основе доски.
    """
    
    def __init__(self, event_bus: EventBus):
        self.event_bus = event_bus
        self.current_phase = GamePhase.BETWEEN_HANDS
        self.last_phase = GamePhase.BETWEEN_HANDS
    
    def update(self, table: GameTable):
        """
        Обновить фазу игры на основе текущего состояния доски.
        Генерирует события при смене фазы.
        """
        old_phase = self.current_phase
        new_phase = self._detect_phase(table)
        
        if new_phase != old_phase:
            self.current_phase = new_phase
            self.last_phase = old_phase
            
            # Генерируем события для смены фазы
            if old_phase == GamePhase.PREFLOP and new_phase == GamePhase.FLOP:
                self.event_bus.emit_custom(EventType.FLOP_DEALT, {
                    'community_cards': [str(c) for c in table.board.community_cards]
                })
            
            elif old_phase == GamePhase.FLOP and new_phase == GamePhase.TURN:
                self.event_bus.emit_custom(EventType.TURN_DEALT, {
                    'community_cards': [str(c) for c in table.board.community_cards]
                })
            
            elif old_phase == GamePhase.TURN and new_phase == GamePhase.RIVER:
                self.event_bus.emit_custom(EventType.RIVER_DEALT, {
                    'community_cards': [str(c) for c in table.board.community_cards]
                })
            
            # Общее событие смены фазы
            self.event_bus.emit_custom(EventType.PHASE_CHANGED, {
                'old_phase': old_phase.value,
                'new_phase': new_phase.value
            })
            
            # Обновляем в таблице
            table.board.phase = new_phase
    
    def _detect_phase(self, table: GameTable) -> GamePhase:
        """
        Детектировать текущую фазу на основе количества карт на борде.
        """
        board_size = len(table.board.community_cards)
        
        # Проверяем активных игроков
        active_players = table.get_active_players()
        
        # Если осталось 0 или 1 активный игрок, это showdown или hand ended
        if len(active_players) <= 1:
            return GamePhase.SHOWDOWN
        
        # По количеству карт на борде определяем фазу
        if board_size == 0:
            return GamePhase.PREFLOP
        elif board_size == 3:
            return GamePhase.FLOP
        elif board_size == 4:
            return GamePhase.TURN
        elif board_size == 5:
            return GamePhase.RIVER
        else:
            # Fallback
            return table.board.phase
    
    def get_current_phase(self) -> GamePhase:
        """Получить текущую фазу"""
        return self.current_phase
    
    def is_preflop(self) -> bool:
        return self.current_phase == GamePhase.PREFLOP
    
    def is_postflop(self) -> bool:
        return self.current_phase in (GamePhase.FLOP, GamePhase.TURN, GamePhase.RIVER)
    
    def is_flop(self) -> bool:
        return self.current_phase == GamePhase.FLOP
    
    def is_turn(self) -> bool:
        return self.current_phase == GamePhase.TURN
    
    def is_river(self) -> bool:
        return self.current_phase == GamePhase.RIVER
