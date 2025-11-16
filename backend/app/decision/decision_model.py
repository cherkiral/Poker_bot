# -*- coding: utf-8 -*-
"""
decision_model.py (РАСШИРЕННАЯ ВЕРСИЯ)

Модель принятия решений для всех улиц (preflop, flop, turn, river)
с учётом действий оппонентов и борда.
"""

from typing import Optional, Dict, List, Tuple
from enum import Enum


class Street(Enum):
    """Улицы торговли"""
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"


class Position(Enum):
    """Позиции за столом"""
    SMALL_BLIND = "SB"
    BIG_BLIND = "BB"
    EARLY = "EP"
    MIDDLE = "MP"
    LATE = "LP"
    BUTTON = "BTN"


class BoardTexture(Enum):
    """Текстура борда"""
    PAIRED = "paired"
    COORDINATED = "coordinated"
    DRY = "dry"
    MONOTONE = "monotone"


class OpponentAction:
    """Действие оппонента"""

    def __init__(self, player_id: str, action: str, bet_size: float, stack: float):
        self.player_id = player_id
        self.action = action
        self.bet_size = bet_size
        self.stack = stack
        self.aggression_level = self._calculate_aggression()

    def _calculate_aggression(self) -> str:
        """Определяет агрессивность действия"""
        if self.action in ['BET', 'RAISE', 'ALLIN']:
            return 'aggressive'
        elif self.action in ['CALL']:
            return 'passive'
        else:
            return 'neutral'


class HandEvaluator:
    """Оценивает силу стартовой руки"""

    PREMIUM_HANDS = {
        'AA', 'KK', 'QQ', 'AKs', 'AKo'
    }

    STRONG_HANDS = {
        'JJ', 'TT', 'AQs', 'AQo', 'KQs', 'KQo'
    }

    GOOD_HANDS = {
        '99', '88', 'AJs', 'AJo', 'KJs', 'KJo', 'QJs', 'AT+', 'A9s'
    }

    @classmethod
    def evaluate_hand(cls, hole_cards: List[str]) -> str:
        """
        Оценивает силу стартовой руки.
        hole_cards: список из 2 карт, например ['As', 'Kh']
        """
        if not hole_cards or len(hole_cards) < 2:
            return 'weak'

        card1, card2 = hole_cards[0], hole_cards[1]

        # Нормализуем формат
        hand = cls._normalize_hand(card1, card2)

        if hand in cls.PREMIUM_HANDS:
            return 'premium'
        elif hand in cls.STRONG_HANDS:
            return 'strong'
        elif hand in cls.GOOD_HANDS:
            return 'good'
        elif cls._is_medium_hand(card1, card2):
            return 'medium'
        else:
            return 'weak'

    @staticmethod
    def _normalize_hand(card1: str, card2: str) -> str:
        """Нормализует две карты в единый формат"""
        rank1, suit1 = card1[0], card1[1] if len(card1) > 1 else ''
        rank2, suit2 = card2[0], card2[1] if len(card2) > 1 else ''

        # Сортируем по рейнгам
        rank_order = {'A': 14, 'K': 13, 'Q': 12, 'J': 11, 'T': 10, '9': 9, '8': 8, '7': 7, '6': 6, '5': 5, '4': 4,
                      '3': 3, '2': 2}

        r1 = rank_order.get(rank1, 0)
        r2 = rank_order.get(rank2, 0)

        # Если одинаковые рейнги - это пара
        if r1 == r2:
            return f"{rank1}{rank2}"

        # Сортируем так чтобы выше был сначала
        if r1 > r2:
            high, low = rank1, rank2
        else:
            high, low = rank2, rank1

        # Проверяем масть
        is_suited = suit1 == suit2 if suit1 and suit2 else False
        suffix = 's' if is_suited else 'o'

        return f"{high}{low}{suffix}"

    @staticmethod
    def _is_medium_hand(card1: str, card2: str) -> bool:
        """Проверяет, является ли рука средней силы"""
        return True


class DecisionModel:
    """Модель принятия решений для префлопа"""

    def __init__(self):
        """Инициализация модели"""
        self.hand_evaluator = HandEvaluator()
        self.action_table = self._build_action_table()

    def _build_action_table(self) -> Dict[Tuple, str]:
        """Строит таблицу действий на основе позиции и силы руки"""
        table = {}

        # EARLY POSITION (EP) - консервативно
        table[(Position.EARLY, 'premium')] = 'RAISE'
        table[(Position.EARLY, 'strong')] = 'RAISE'
        table[(Position.EARLY, 'good')] = 'CALL'
        table[(Position.EARLY, 'medium')] = 'FOLD'
        table[(Position.EARLY, 'weak')] = 'FOLD'

        # MIDDLE POSITION (MP)
        table[(Position.MIDDLE, 'premium')] = 'RAISE'
        table[(Position.MIDDLE, 'strong')] = 'RAISE'
        table[(Position.MIDDLE, 'good')] = 'CALL'
        table[(Position.MIDDLE, 'medium')] = 'CALL'
        table[(Position.MIDDLE, 'weak')] = 'FOLD'

        # LATE POSITION (LP) - агрессивнее
        table[(Position.LATE, 'premium')] = 'RAISE'
        table[(Position.LATE, 'strong')] = 'RAISE'
        table[(Position.LATE, 'good')] = 'CALL'
        table[(Position.LATE, 'medium')] = 'CALL'
        table[(Position.LATE, 'weak')] = 'CALL'

        # BUTTON (BTN) - максимально агрессивно
        table[(Position.BUTTON, 'premium')] = 'RAISE'
        table[(Position.BUTTON, 'strong')] = 'RAISE'
        table[(Position.BUTTON, 'good')] = 'RAISE'
        table[(Position.BUTTON, 'medium')] = 'CALL'
        table[(Position.BUTTON, 'weak')] = 'CALL'

        # BLIND POSITIONS
        table[(Position.SMALL_BLIND, 'premium')] = 'RAISE'
        table[(Position.SMALL_BLIND, 'strong')] = 'CALL'
        table[(Position.SMALL_BLIND, 'good')] = 'CALL'
        table[(Position.SMALL_BLIND, 'medium')] = 'FOLD'
        table[(Position.SMALL_BLIND, 'weak')] = 'FOLD'

        table[(Position.BIG_BLIND, 'premium')] = 'RAISE'
        table[(Position.BIG_BLIND, 'strong')] = 'RAISE'
        table[(Position.BIG_BLIND, 'good')] = 'CHECK'
        table[(Position.BIG_BLIND, 'medium')] = 'CHECK'
        table[(Position.BIG_BLIND, 'weak')] = 'CHECK'

        return table

    def get_position(self, player_id: str, dealer_pos: str, player_order: List[str]) -> Position:
        """Определяет позицию игрока относительно дилера"""
        try:
            dealer_idx = player_order.index(dealer_pos)
            player_idx = player_order.index(player_id)
        except ValueError:
            return Position.MIDDLE

        num_players = len(player_order)
        distance = (player_idx - dealer_idx) % num_players

        if distance == 1:
            return Position.SMALL_BLIND
        elif distance == 2:
            return Position.BIG_BLIND
        elif 3 <= distance <= 4:
            return Position.EARLY
        elif 5 <= distance <= 6:
            return Position.MIDDLE
        elif 7 <= distance <= 8:
            return Position.LATE
        else:
            return Position.BUTTON

    def decide(self,
               player_id: str,
               hole_cards: List[str],
               dealer_pos: str,
               player_order: List[str],
               current_action: Optional[str] = None) -> Dict:
        """
        Принимает решение для игрока.
        """

        # Определяем позицию
        position = self.get_position(player_id, dealer_pos, player_order)

        # Оцениваем руку
        hand_strength = self.hand_evaluator.evaluate_hand(hole_cards)

        # Смотрим в таблицу
        key = (position, hand_strength)
        action = self.action_table.get(key, 'FOLD')

        return {
            'player_id': player_id,
            'action': action,
            'position': position.value,
            'hand_strength': hand_strength,
            'hole_cards': hole_cards,
            'reason': f"Position: {position.value}, Hand: {hand_strength}"
        }


class BoardAnalyzer:
    """Анализирует текстуру борда"""

    @staticmethod
    def analyze_flop(board_cards: List[str]) -> Dict:
        """Анализирует флоп"""
        if len(board_cards) < 3:
            return {'texture': BoardTexture.DRY, 'paired': False, 'flush_draw': False}

        card1, card2, card3 = board_cards[:3]

        # Проверяем на пару
        ranks = [c[0] for c in board_cards[:3]]
        paired = len(ranks) != len(set(ranks))

        # Проверяем на флеш-дро
        suits = [c[1] if len(c) > 1 else '' for c in board_cards[:3]]
        flush_draw = len([s for s in suits if s]) >= 2

        # Определяем текстуру
        if paired:
            texture = BoardTexture.PAIRED
        elif flush_draw or len(set(ranks)) <= 2:
            texture = BoardTexture.COORDINATED
        else:
            texture = BoardTexture.DRY

        return {
            'texture': texture,
            'paired': paired,
            'flush_draw': flush_draw,
            'high_card': max(ranks, default='2')
        }

    @staticmethod
    def analyze_turn_river(board_cards: List[str]) -> Dict:
        """Анализирует терн/ривер"""
        analysis = BoardAnalyzer.analyze_flop(board_cards[:3])

        if len(board_cards) >= 4:
            suits = [c[1] if len(c) > 1 else '' for c in board_cards]
            if len([s for s in suits if s]) >= 5:
                analysis['completed_flush'] = True

        return analysis


class PostflopEvaluator:
    """Оценивает силу руки после флопа"""

    RANK_ORDER = {'A': 14, 'K': 13, 'Q': 12, 'J': 11, 'T': 10, '9': 9, '8': 8, '7': 7, '6': 6, '5': 5, '4': 4, '3': 3,
                  '2': 2}

    @classmethod
    def evaluate_hand_vs_board(cls, hole_cards: List[str], board_cards: List[str]) -> str:
        """Оценивает силу руки после флопа"""
        if len(hole_cards) < 2 or len(board_cards) < 3:
            return 'weak'

        hand_ranks = [cls.RANK_ORDER.get(c[0], 0) for c in hole_cards]
        board_ranks = [cls.RANK_ORDER.get(c[0], 0) for c in board_cards]

        # Проверяем на пару
        if hand_ranks[0] == hand_ranks[1]:
            return 'strong'

        # Проверяем на пару с бордом
        if hand_ranks[0] in board_ranks or hand_ranks[1] in board_ranks:
            if hand_ranks[0] == max(board_ranks) or hand_ranks[1] == max(board_ranks):
                return 'strong'
            else:
                return 'medium'

        # Проверяем на оверкарты
        if hand_ranks[0] > max(board_ranks) and hand_ranks[1] > max(board_ranks):
            return 'medium'

        return 'weak'

    @classmethod
    def count_outs(cls, hole_cards: List[str], board_cards: List[str]) -> int:
        """Подсчитывает примерное количество аутов"""
        hand_strength = cls.evaluate_hand_vs_board(hole_cards, board_cards)

        if hand_strength == 'weak':
            return 15
        elif hand_strength == 'medium':
            return 8
        else:
            return 0

    @classmethod
    def calculate_pot_odds(cls, call_amount: float, pot_size: float) -> float:
        """Рассчитывает шансы банка"""
        if call_amount == 0:
            return 0
        return call_amount / (pot_size + call_amount)


class PostflopDecisionModel:
    """Модель решений для постфлопа"""

    def __init__(self):
        self.board_analyzer = BoardAnalyzer()
        self.hand_evaluator = PostflopEvaluator()

    def decide_postflop(self,
                        player_id: str,
                        hole_cards: List[str],
                        board_cards: List[str],
                        street: Street,
                        pot_size: float,
                        call_amount: float,
                        player_stack: float,
                        opponent_actions: List[OpponentAction]) -> Dict:
        """Принимает решение на постфлопе"""

        board_analysis = self.board_analyzer.analyze_flop(board_cards)
        hand_strength = self.hand_evaluator.evaluate_hand_vs_board(hole_cards, board_cards)
        outs = self.hand_evaluator.count_outs(hole_cards, board_cards)
        pot_odds = self.hand_evaluator.calculate_pot_odds(call_amount, pot_size)
        opponent_aggression = self._analyze_opponent_actions(opponent_actions)

        action = self._decide_action(
            hand_strength=hand_strength,
            board_analysis=board_analysis,
            pot_odds=pot_odds,
            outs=outs,
            call_amount=call_amount,
            player_stack=player_stack,
            opponent_aggression=opponent_aggression,
            street=street
        )

        return {
            'player_id': player_id,
            'action': action,
            'street': street.value,
            'hand_strength': hand_strength,
            'board_texture': board_analysis['texture'].value,
            'pot_odds': f"{pot_odds:.2%}",
            'outs': outs,
            'reason': self._explain_decision(hand_strength, pot_odds, outs)
        }

    def _analyze_opponent_actions(self, opponent_actions: List[OpponentAction]) -> Dict:
        """Анализирует паттерны действий оппонентов"""
        if not opponent_actions:
            return {'avg_aggression': 'neutral', 'last_action': None}

        aggressive_count = len([a for a in opponent_actions if a.aggression_level == 'aggressive'])

        if len(opponent_actions) > 0:
            aggression_level = 'aggressive' if aggressive_count > len(opponent_actions) / 2 else 'passive'
        else:
            aggression_level = 'neutral'

        return {
            'avg_aggression': aggression_level,
            'last_action': opponent_actions[-1].action if opponent_actions else None,
            'num_actions': len(opponent_actions)
        }

    def _decide_action(self,
                       hand_strength: str,
                       board_analysis: Dict,
                       pot_odds: float,
                       outs: int,
                       call_amount: float,
                       player_stack: float,
                       opponent_aggression: Dict,
                       street: Street) -> str:
        """Определяет действие на основе всех факторов"""

        if call_amount == 0:
            if hand_strength in ['strong', 'nutted']:
                return 'BET'
            else:
                return 'CHECK'

        expected_value = (1 - pot_odds) * (outs / 46) * 2 - pot_odds

        if hand_strength == 'strong' or hand_strength == 'nutted':
            if player_stack > call_amount * 2:
                return 'RAISE'
            else:
                return 'CALL'

        elif hand_strength == 'medium':
            if expected_value > 0 or call_amount < pot_odds * player_stack:
                return 'CALL'
            else:
                return 'FOLD'

        else:
            if outs > 10:
                return 'CALL'
            else:
                return 'FOLD'

    def _explain_decision(self, hand_strength: str, pot_odds: float, outs: int) -> str:
        """Объясняет принятое решение"""
        return f"Hand: {hand_strength}, Pot odds: {pot_odds:.2%}, Outs: {outs}"
