# -*- coding: utf-8 -*-
"""
core/state_manager.py

StateManager - центральный компонент, который:
1. Держит текущее состояние игрового стола
2. Обновляет его на основе input data (видение + распознавание)
3. Детектирует события (изменения состояния)
4. Генерирует события через EventBus
5. Публикует снимки состояния для подписчиков
"""

from typing import Dict, Optional, List, Tuple
from dataclasses import replace
import time

from backend.app.core.state import (
    GameTable, Player, Board, GamePhase, Card, PlayerStatus, 
    ActionType, PlayerAction
)
from backend.app.core.events import EventBus, EventType
from backend.app.core.game_flow import GameFlowEngine


class StateManager:
    """
    Менеджер состояния стола.
    
    Workflow:
    1. Получает raw data (распознанные баннеры, карты, стеки)
    2. Сравнивает с предыдущим состоянием
    3. Детектирует события (что изменилось)
    4. Обновляет GameTable
    5. Публикует события через EventBus
    """
    
    def __init__(self, table_id: str, event_bus: EventBus):
        self.table_id = table_id
        self.event_bus = event_bus
        self.game_flow = GameFlowEngine(event_bus)
        
        # Текущее состояние
        self.current_state = GameTable(table_id=table_id)
        self.previous_state: Optional[GameTable] = None
        
        # Кэш для детекции изменений
        self._last_player_stacks: Dict[str, float] = {}
        self._last_action_count = 0
    
    def update_vision_data(self, vision_data: Dict):
        """
        Обновить состояние на основе данных с видения.
        
        vision_data структура:
        {
            'players': {
                'P1': {
                    'position': 'BTN',
                    'stack': 1000.0,
                    'cards': ['AS', 'KS'],  # только для героя
                    'name': 'Player1'
                },
                ...
            },
            'board': {
                'cards': ['2H', '3D', '4C'],  # пустой список если нет карт
                'pot': 150.0
            },
            'hero_id': 'P1',  # если есть
            'hand_number': 42,
            'sb_amount': 1.0,
            'bb_amount': 2.0
        }
        """
        # Сохраняем предыдущее состояние
        self.previous_state = replace(self.current_state)
        
        # --- Обновляем игроков ---
        if 'players' in vision_data:
            for player_id, pdata in vision_data['players'].items():
                if player_id not in self.current_state.players:
                    # Новый игрок присоединился
                    new_player = Player(
                        player_id=player_id,
                        position=pdata.get('position', ''),
                        stack=float(pdata.get('stack', 0.0)),
                        name=pdata.get('name', '')
                    )
                    self.current_state.players[player_id] = new_player
                    self.event_bus.emit_custom(EventType.PLAYER_JOINED, {
                        'player_id': player_id,
                        'position': new_player.position,
                        'stack': new_player.stack
                    })
                else:
                    # Обновляем существующего
                    player = self.current_state.players[player_id]
                    
                    # Проверяем изменение стека
                    new_stack = float(pdata.get('stack', player.stack))
                    if new_stack != player.stack:
                        stack_diff = new_stack - player.stack
                        player.stack = new_stack
                        self.event_bus.emit_custom(EventType.STACK_CHANGED, {
                            'player_id': player_id,
                            'old_stack': player.stack - stack_diff,
                            'new_stack': new_stack,
                            'difference': stack_diff
                        })
                    
                    # Обновляем позицию
                    if 'position' in pdata:
                        player.position = pdata['position']
                    
                    # Обновляем карты (только для героя, обычно)
                    if 'cards' in pdata and pdata['cards']:
                        cards = []
                        for card_str in pdata['cards']:
                            c = Card.from_string(card_str)
                            if c:
                                cards.append(c)
                        player.cards = cards
        
        # --- Обновляем доску ---
        if 'board' in vision_data:
            board_data = vision_data['board']
            
            # Карты на борде
            if 'cards' in board_data:
                cards = []
                for card_str in board_data['cards']:
                    c = Card.from_string(card_str)
                    if c:
                        cards.append(c)
                self.current_state.board.community_cards = cards
            
            # Банк
            if 'pot' in board_data:
                self.current_state.board.pot = float(board_data['pot'])
        
        # --- Метаданные раунда ---
        if 'hero_id' in vision_data:
            self.current_state.hero_id = vision_data['hero_id']
        if 'hand_number' in vision_data:
            self.current_state.hand_number = vision_data['hand_number']
        if 'sb_amount' in vision_data:
            self.current_state.sb_amount = float(vision_data['sb_amount'])
        if 'bb_amount' in vision_data:
            self.current_state.bb_amount = float(vision_data['bb_amount'])
        
        # Обновляем timestamp
        self.current_state.timestamp = time.time()
        
        # --- Запускаем Game Flow Engine для смены фаз ---
        self.game_flow.update(self.current_state)
        
        # --- Публикуем снимок состояния ---
        self.event_bus.emit_custom(EventType.STATE_SNAPSHOT, {
            'state': self.current_state.to_dict()
        })
    
    def get_state(self) -> GameTable:
        """Получить текущее состояние"""
        return self.current_state
    
    def get_hero_cards(self) -> Optional[List[Card]]:
        """Получить карты героя"""
        hero = self.current_state.get_hero()
        if hero:
            return hero.cards
        return None
    
    def get_board_cards(self) -> List[Card]:
        """Получить карты на борде"""
        return self.current_state.board.community_cards
    
    def get_current_phase(self) -> GamePhase:
        """Получить текущую фазу игры"""
        return self.game_flow.get_current_phase()
    
    def get_opponents(self) -> List[Player]:
        """Получить список оппонентов"""
        return self.current_state.get_opponents()
    
    def get_active_players(self) -> List[Player]:
        """Получить активных игроков"""
        return self.current_state.get_active_players()
    
    def get_total_pot(self) -> float:
        """Получить общий банк"""
        return self.current_state.total_pot()
    
    def detect_player_action(self, player_id: str, action_type: ActionType, amount: float = 0.0):
        """
        Явно зафиксировать действие игрока.
        Можно вызывать из других компонентов если они детектят действия.
        """
        action = PlayerAction(
            player_id=player_id,
            action_type=action_type,
            amount=amount
        )
        self.current_state.action_history.append(action)
        
        # Генерируем соответствующее событие
        event_type_map = {
            ActionType.FOLD: EventType.PLAYER_FOLD,
            ActionType.CHECK: EventType.PLAYER_CHECK,
            ActionType.CALL: EventType.PLAYER_CALL,
            ActionType.BET: EventType.PLAYER_BET,
            ActionType.RAISE: EventType.PLAYER_RAISE,
            ActionType.ALL_IN: EventType.PLAYER_ALL_IN,
        }
        
        if action_type in event_type_map:
            self.event_bus.emit_custom(event_type_map[action_type], {
                'player_id': player_id,
                'amount': amount
            })
    
    def reset_for_new_hand(self):
        """
        Сбросить состояние для новой раздачи.
        Сохраняет информацию об игроках, но очищает картинку.
        """
        self.current_state.action_history = []
        self.current_state.board.community_cards = []
        self.current_state.board.phase = GamePhase.PREFLOP
        
        # Очищаем карты у всех
        for player in self.current_state.players.values():
            player.cards = []
            player.status = PlayerStatus.ACTIVE
            player.bet_amount = 0.0
        
        self.current_state.hand_number += 1
        self.event_bus.emit_custom(EventType.NEW_HAND, {
            'hand_number': self.current_state.hand_number
        })
