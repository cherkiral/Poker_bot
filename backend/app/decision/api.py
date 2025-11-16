# -*- coding: utf-8 -*-
"""
decision/decision_api.py

API для доступа к игровому состоянию.
Это то, что будет использовать модель/скрипт для принятия решений.
"""

from typing import Dict, List, Optional, Tuple
from backend.app.core.state import GameTable, Player, Card, GamePhase
from backend.app.core.state_manager import StateManager


class DecisionAPI:
    """
    Публичный API для работы с состоянием игры.
    Используется моделью для получения информации и принятия решений.
    """
    
    def __init__(self, state_manager: StateManager):
        self.state_manager = state_manager
    
    # --- Информация о герое ---
    
    def get_hero_cards(self) -> Optional[List[str]]:
        """Получить карты героя в виде строк ['AS', 'KD']"""
        cards = self.state_manager.get_hero_cards()
        return [str(c) for c in cards] if cards else None
    
    def get_hero_position(self) -> Optional[str]:
        """Получить позицию героя"""
        hero = self.state_manager.current_state.get_hero()
        return hero.position if hero else None
    
    def get_hero_stack(self) -> float:
        """Получить стек героя"""
        hero = self.state_manager.current_state.get_hero()
        return hero.stack if hero else 0.0
    
    def get_hero_bet_amount(self) -> float:
        """Сколько героя уже вложил в банк"""
        hero = self.state_manager.current_state.get_hero()
        return hero.bet_amount if hero else 0.0
    
    # --- Информация о доске ---
    
    def get_board_cards(self) -> List[str]:
        """Получить карты на борде"""
        return [str(c) for c in self.state_manager.get_board_cards()]
    
    def get_current_phase(self) -> str:
        """Получить текущую фазу (preflop/flop/turn/river)"""
        return self.state_manager.get_current_phase().value
    
    def get_is_preflop(self) -> bool:
        """Являемся ли на preflop"""
        return self.state_manager.game_flow.is_preflop()
    
    def get_is_postflop(self) -> bool:
        """Находимся ли на postflop"""
        return self.state_manager.game_flow.is_postflop()
    
    # --- Информация о банке ---
    
    def get_pot(self) -> float:
        """Получить размер банка на доске"""
        return self.state_manager.current_state.board.pot
    
    def get_total_pot(self) -> float:
        """Получить общий банк (доска + ставки)"""
        return self.state_manager.get_total_pot()
    
    def get_pot_odds(self) -> float:
        """
        Получить odds для колла.
        odds = call_amount / (pot + call_amount)
        """
        pot = self.get_total_pot()
        # Минимальный коллируемый аммаунт нужно получить от логики
        # Для простоты - смотрим на максимальную ставку на столе
        max_bet = max([p.bet_amount for p in self.state_manager.current_state.players.values()], default=0.0)
        hero_bet = self.get_hero_bet_amount()
        call_amount = max(0, max_bet - hero_bet)
        
        if call_amount == 0:
            return 0.0  # Бесплатно играем
        
        return call_amount / (pot + call_amount)
    
    # --- Информация об оппонентах ---
    
    def get_opponents_count(self) -> int:
        """Количество активных оппонентов"""
        return len(self.state_manager.get_opponents())
    
    def get_opponents_stacks(self) -> Dict[str, float]:
        """Стеки оппонентов {player_id: stack}"""
        return {p.player_id: p.stack for p in self.state_manager.get_opponents()}
    
    def get_opponents_info(self) -> List[Dict]:
        """Детальная информация об оппонентах"""
        info = []
        for opponent in self.state_manager.get_opponents():
            info.append({
                'player_id': opponent.player_id,
                'position': opponent.position,
                'stack': opponent.stack,
                'bet_amount': opponent.bet_amount,
                'status': opponent.status.value,
                'name': opponent.name
            })
        return info
    
    def get_active_players_count(self) -> int:
        """Количество активных игроков (включая героя)"""
        return len(self.state_manager.get_active_players())
    
    # --- История действий ---
    
    def get_action_history(self) -> List[Dict]:
        """Получить историю действий текущего раунда"""
        history = []
        for action in self.state_manager.current_state.action_history:
            history.append({
                'player_id': action.player_id,
                'action': action.action_type.value,
                'amount': action.amount,
                'timestamp': action.timestamp
            })
        return history
    
    def get_last_actions(self, count: int = 5) -> List[Dict]:
        """Получить последние N действий"""
        return self.get_action_history()[-count:]
    
    # --- Утилиты ---
    
    def get_full_state(self) -> Dict:
        """Получить полное состояние как словарь"""
        return self.state_manager.current_state.to_dict()
    
    def get_blinds(self) -> Tuple[float, float]:
        """Получить (SB, BB)"""
        state = self.state_manager.current_state
        return (state.sb_amount, state.bb_amount)
    
    def get_hand_number(self) -> int:
        """Номер текущей раздачи"""
        return self.state_manager.current_state.hand_number
    
    # --- Рекомендации / Helper методы ---
    
    def is_hero_in_sb(self) -> bool:
        """Находится ли герой на small blind"""
        hero = self.state_manager.current_state.get_hero()
        return hero and hero.position == "SB" if hero else False
    
    def is_hero_in_bb(self) -> bool:
        """Находится ли герой на big blind"""
        hero = self.state_manager.current_state.get_hero()
        return hero and hero.position == "BB" if hero else False
    
    def is_hero_in_button(self) -> bool:
        """Находится ли герой на кнопке"""
        hero = self.state_manager.current_state.get_hero()
        return hero and hero.position == "BTN" if hero else False
    
    def is_hero_first_to_act(self) -> bool:
        """Герой первый в действии?"""
        # Упрощённая логика - нужна информация кто действовал
        return len(self.get_action_history()) == 0
    
    def get_remaining_players(self) -> int:
        """Сколько игроков осталось в раунде"""
        return self.get_active_players_count()
    
    def get_chip_leader(self) -> Optional[Dict]:
        """Получить игрока с максимальным стеком"""
        players = self.state_manager.current_state.players.values()
        if not players:
            return None
        leader = max(players, key=lambda p: p.stack)
        return {
            'player_id': leader.player_id,
            'stack': leader.stack,
            'position': leader.position
        }
    
    def get_min_stack(self) -> float:
        """Минимальный стек на столе"""
        players = self.state_manager.current_state.players.values()
        if not players:
            return 0.0
        return min(p.stack for p in players)
    
    def get_max_stack(self) -> float:
        """Максимальный стек на столе"""
        players = self.state_manager.current_state.players.values()
        if not players:
            return 0.0
        return max(p.stack for p in players)
    
    def get_avg_stack(self) -> float:
        """Средний стек на столе"""
        players = list(self.state_manager.current_state.players.values())
        if not players:
            return 0.0
        return sum(p.stack for p in players) / len(players)
    
    def get_stack_sizes(self) -> Dict[str, float]:
        """
        Получить размеры стеков в BB.
        Полезно для принятия решений об all-in.
        """
        bb = self.state_manager.current_state.bb_amount
        if bb == 0:
            return {}
        return {p.player_id: p.stack / bb for p in self.state_manager.current_state.players.values()}
