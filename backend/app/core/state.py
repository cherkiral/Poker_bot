# -*- coding: utf-8 -*-
"""
core/state.py

Структуры данных для представления состояния игрового стола.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import time


class CardSuit(str, Enum):
    HEARTS = "♥"
    DIAMONDS = "♦"
    CLUBS = "♣"
    SPADES = "♠"


class CardRank(str, Enum):
    ACE = "A"
    KING = "K"
    QUEEN = "Q"
    JACK = "J"
    TEN = "10"
    NINE = "9"
    EIGHT = "8"
    SEVEN = "7"
    SIX = "6"
    FIVE = "5"
    FOUR = "4"
    THREE = "3"
    TWO = "2"


class GamePhase(str, Enum):
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"
    BETWEEN_HANDS = "between_hands"


class PlayerStatus(str, Enum):
    ACTIVE = "active"
    FOLDED = "folded"
    ALL_IN = "all_in"
    SITTING_OUT = "sitting_out"


class ActionType(str, Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all_in"
    POST_BLIND = "post_blind"


@dataclass
class Card:
    """Представление карты"""
    rank: CardRank
    suit: CardSuit

    def __str__(self):
        return f"{self.rank.value}{self.suit.value}"

    @staticmethod
    def from_string(s: str) -> Optional['Card']:
        """Парсить строку типа 'AH', 'KD', '10S' в Card"""
        if not s or len(s) < 2:
            return None
        
        suit_map = {'H': CardSuit.HEARTS, 'D': CardSuit.DIAMONDS, 
                    'C': CardSuit.CLUBS, 'S': CardSuit.SPADES}
        rank_map = {r.value: r for r in CardRank}
        
        suit_char = s[-1].upper()
        rank_str = s[:-1].upper()
        
        if suit_char not in suit_map or rank_str not in rank_map:
            return None
        
        return Card(rank=rank_map[rank_str], suit=suit_map[suit_char])


@dataclass
class PlayerAction:
    """Действие игрока"""
    player_id: str
    action_type: ActionType
    amount: float = 0.0
    timestamp: float = field(default_factory=time.time)
    
    def to_dict(self):
        return {
            'player_id': self.player_id,
            'action_type': self.action_type.value,
            'amount': self.amount,
            'timestamp': self.timestamp
        }


@dataclass
class Player:
    """Игрок на столе"""
    player_id: str
    position: str  # "BTN", "SB", "BB", "UTG", "UTG+1", "CO", "HJ", "LJ"
    stack: float = 0.0
    bet_amount: float = 0.0
    status: PlayerStatus = PlayerStatus.ACTIVE
    cards: List[Card] = field(default_factory=list)
    name: str = ""
    
    def to_dict(self):
        return {
            'player_id': self.player_id,
            'position': self.position,
            'stack': self.stack,
            'bet_amount': self.bet_amount,
            'status': self.status.value,
            'cards': [str(c) for c in self.cards],
            'name': self.name
        }


@dataclass
class Board:
    """Состояние доски (борд)"""
    phase: GamePhase = GamePhase.PREFLOP
    community_cards: List[Card] = field(default_factory=list)
    pot: float = 0.0
    
    def to_dict(self):
        return {
            'phase': self.phase.value,
            'community_cards': [str(c) for c in self.community_cards],
            'pot': self.pot
        }


@dataclass
class GameTable:
    """Полное состояние игрового стола"""
    table_id: str
    timestamp: float = field(default_factory=time.time)
    
    # Игроки
    players: Dict[str, Player] = field(default_factory=dict)  # player_id -> Player
    
    # Герой (игрок, которого мы отслеживаем)
    hero_id: Optional[str] = None
    
    # Состояние доски
    board: Board = field(default_factory=Board)
    
    # История действий в текущем раунде
    action_history: List[PlayerAction] = field(default_factory=list)
    
    # Метаданные раунда
    hand_number: int = 0
    sb_amount: float = 0.0
    bb_amount: float = 0.0
    
    def get_hero(self) -> Optional[Player]:
        """Получить объект героя"""
        if self.hero_id:
            return self.players.get(self.hero_id)
        return None
    
    def get_active_players(self) -> List[Player]:
        """Получить активных игроков"""
        return [p for p in self.players.values() 
                if p.status in (PlayerStatus.ACTIVE, PlayerStatus.ALL_IN)]
    
    def get_opponents(self) -> List[Player]:
        """Получить оппонентов (все кроме героя)"""
        return [p for p in self.players.values() if p.player_id != self.hero_id]
    
    def total_pot(self) -> float:
        """Общий банк = банк на доске + все ставки игроков"""
        return self.board.pot + sum(p.bet_amount for p in self.players.values())
    
    def to_dict(self):
        """Сериализация в словарь"""
        return {
            'table_id': self.table_id,
            'timestamp': self.timestamp,
            'hand_number': self.hand_number,
            'players': {pid: p.to_dict() for pid, p in self.players.items()},
            'hero_id': self.hero_id,
            'board': self.board.to_dict(),
            'action_history': [a.to_dict() for a in self.action_history],
            'sb_amount': self.sb_amount,
            'bb_amount': self.bb_amount
        }
