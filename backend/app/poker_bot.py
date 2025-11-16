# -*- coding: utf-8 -*-
"""
poker_bot.py - Главный класс PokerBot
"""

from typing import Optional, List, Dict, Tuple
import time
import numpy as np
import torch

from backend.app.core.events import EventBus, EventType
from backend.app.core.state_manager import StateManager
from backend.app.vision.vision_pipeline import VisionPipeline
from backend.app.storage.logger import JSONLogger, EventLogger, StateSnapshotLogger, AnalyticsCollector
from backend.app.decision.api import DecisionAPI
from backend.app.decision.decision_model import DecisionModel, PostflopDecisionModel, Street
from backend.app.recognition.ocr import OCRReader
from backend.app.recognition.cards import CardRecognizer
from backend.app.recognition.stacks import StackManager
from backend.app.recognition.actions import ActionProcessor
from backend.app.visualization.dash_app import DashGameVisualization


class PokerBot:
    """Главный класс бота"""

    def __init__(self, debug_banners: bool = True, enable_decisions: bool = False):
        """Инициализация"""
        print("[INIT] Инициализация PokerBot...\n")

        self.enable_decisions = enable_decisions

        # Event Bus
        self.event_bus = EventBus()
        print("[OK] EventBus создан")

        # StateManager
        self.state_manager = StateManager(table_id="table_1", event_bus=self.event_bus)
        print("[OK] StateManager создан")

        # Vision Pipeline
        self.vision_pipeline = VisionPipeline(debug_banners=debug_banners, debug_freq=30)
        self.config = self.vision_pipeline.get_config()
        print("[OK] VisionPipeline создан с конфигами")

        # JSON Logger
        self.json_logger = JSONLogger(session_dir="poker_sessions")
        self.event_logger = EventLogger(self.json_logger)
        self.state_snapshot_logger = StateSnapshotLogger(self.json_logger)

        self.event_bus.subscribe_to_all(self.event_logger.on_event)
        self.event_bus.subscribe(EventType.STATE_SNAPSHOT, self.state_snapshot_logger.on_state)
        print("[OK] Логирование подключено")

        # Analytics
        self.analytics = AnalyticsCollector()
        self.event_bus.subscribe_to_all(self.analytics.on_event)
        print("[OK] Analytics подключена")

        # OCR Reader
        print("[INIT] Загружаю OCR модель...")
        gpu = torch.cuda.is_available()
        self.ocr_reader = OCRReader(gpu=gpu)
        print("[OK] OCR модель загружена")

        # Decision API
        self.decision_api = DecisionAPI(self.state_manager)
        print("[OK] DecisionAPI создан")

        # Decision Models
        self.decision_model = None
        self.postflop_model = None
        self.recent_actions = {}

        if self.enable_decisions:
            self.decision_model = DecisionModel()
            self.postflop_model = PostflopDecisionModel()
            print("[OK] Decision Models созданы")

        print()

        # Dash visualization
        self.dash_app = None
        self.dash_thread = None

        if self.enable_decisions:
            print("[INIT] Запускаю Dash приложение...")
            self.dash_app = DashGameVisualization(port=8050, debug=False)
            self.dash_thread = self.dash_app.run_in_thread()
            print("[OK] Dash app запущен на http://localhost:8050")
            time.sleep(2)  # Ждём загрузки

        print()

        # Recognition modules
        self.stack_manager = StackManager(self.ocr_reader, self.config)
        self.action_processor = ActionProcessor(self.ocr_reader, self.event_bus, self.config)
        self.card_recognizer = CardRecognizer(self.vision_pipeline, self.config)

        # State
        self.player_hole_cards = {}
        self.current_board_cards = []
        self.last_phase = None
        self.last_dealer_pos = None

        self.running = False
        self.paused = False
        self.fps = 0.0
        self.last_time = time.time()
        self.frame_count = 0

    def get_hero_position(self) -> Optional[str]:
        """Определяет позицию hero"""
        try:
            player_order = self.config.get('PLAYER_ORDER', [])
            if 'hero' not in player_order:
                return None

            hero_idx = player_order.index('hero')
            if not self.last_dealer_pos or self.last_dealer_pos not in player_order:
                return 'UNKNOWN'

            dealer_idx = player_order.index(self.last_dealer_pos)
            num_players = len(player_order)
            distance = (hero_idx - dealer_idx) % num_players

            positions = {1: 'SB', 2: 'BB'}
            if distance in positions:
                return positions[distance]
            elif 3 <= distance <= 4:
                return 'EP'
            elif 5 <= distance <= 6:
                return 'MP'
            elif 7 <= distance <= 8:
                return 'LP'
            else:
                return 'BTN'
        except Exception as e:
            print(f"[WARN] Ошибка определения позиции: {e}")
            return None

    def get_preflop_recommendation(self, player_id: str) -> Optional[Dict]:
        """Получить рекомендацию для префлопа"""
        if not self.enable_decisions or not self.decision_model:
            return None

        if player_id not in self.player_hole_cards:
            return None

        hole_cards = self.player_hole_cards.get(player_id, [])
        if not hole_cards:
            return None

        try:
            recommendation = self.decision_model.decide(
                player_id=player_id,
                hole_cards=hole_cards,
                dealer_pos=self.last_dealer_pos or 'hero',
                player_order=self.config.get('PLAYER_ORDER', [])
            )
            return recommendation
        except Exception as e:
            print(f"[WARN] Ошибка preflop: {e}")
            return None

    def get_postflop_recommendation(self, player_id: str, pot_size: float = 0,
                                    call_amount: float = 0) -> Optional[Dict]:
        """Получить рекомендацию для постфлопа"""
        if not self.enable_decisions or not self.postflop_model:
            return None

        if player_id not in self.player_hole_cards:
            return None

        hole_cards = self.player_hole_cards.get(player_id, [])
        if not hole_cards or not self.current_board_cards:
            return None

        try:
            recommendation = self.postflop_model.decide_postflop(
                player_id=player_id,
                hole_cards=hole_cards,
                board_cards=self.current_board_cards,
                street=Street(self.last_phase) if self.last_phase in [s.value for s in Street] else Street.FLOP,
                pot_size=pot_size,
                call_amount=call_amount,
                player_stack=self.stack_manager.get_stack(player_id) or 0,
                opponent_actions=self.recent_actions.get(player_id, [])
            )
            return recommendation
        except Exception as e:
            print(f"[WARN] Ошибка postflop: {e}")
            return None

    def update_dash_display(self, current_phase: str):
        """Обновляет Dash дисплей"""
        if not self.dash_app:
            return

        hero_rec = None
        if current_phase == 'preflop':
            hero_rec = self.get_preflop_recommendation('hero')
        elif current_phase in ['flop', 'turn', 'river']:
            hero_rec = self.get_postflop_recommendation('hero', pot_size=0, call_amount=0)

        self.dash_app.update_state(
            hero_cards=self.player_hole_cards.get('hero', []),
            hero_position=self.get_hero_position(),
            hero_recommendation=hero_rec,
            board_cards=self.current_board_cards,
            current_phase=current_phase,
            player_stacks=self.stack_manager.player_stacks,
            fps=self.fps
        )

    def run(self, fps_limit: float = 30.0, duration: float = None):
        """Основной цикл"""
        print("=" * 60)
        print("POKЕРBOT ЗАПУЩЕН")
        if self.enable_decisions:
            print("РЕЖИМ: С МОДЕЛЬЮ РЕШЕНИЙ И DASH ВИЗУАЛИЗАЦИЕЙ")
            print("Откройте http://localhost:8050 в браузере")
        else:
            print("РЕЖИМ: ТОЛЬКО РАСПОЗНАВАНИЕ")
        print("=" * 60 + "\n")

        self.running = True
        start_time = time.time()
        frame_delay = 1.0 / fps_limit if fps_limit > 0 else 0
        previous_banners = {}
        previous_board_cards = []
        last_action_time = {}
        last_dealer_pos = None
        last_card_recognition_time = 0

        try:
            while self.running:
                if duration and (time.time() - start_time) > duration:
                    print("[INFO] Время вышло, завершаем...")
                    break

                if not self.paused:
                    frame = self.vision_pipeline.capture_frame()
                    if frame is None:
                        time.sleep(0.05)
                        continue

                    vision_data = self.vision_pipeline.process_frame(frame)
                    current_phase = vision_data.get('phase', 'unknown')

                    # --- ПРОВЕРЯЕМ СМЕНУ ДИЛЕРА ---
                    current_dealer = vision_data['dealer']
                    current_dealer_pos = None
                    for pos, info in current_dealer.items():
                        if info.get('value') == 'dealer':
                            current_dealer_pos = pos
                            break

                    if current_dealer_pos != last_dealer_pos and current_dealer_pos is not None:
                        print(f"\n[{time.strftime('%H:%M:%S')}] === НОВАЯ РАЗДАЧА (дилер на {current_dealer_pos}) ===")
                        last_dealer_pos = current_dealer_pos
                        self.stack_manager.initialize_stacks(frame)
                        self.player_hole_cards = {}
                        last_action_time = {}

                    # --- РАСПОЗНАВАНИЕ КАРТ HERO РАЗ В 5 СЕКУНД ---
                    now = time.time()
                    if now - last_card_recognition_time > 5.0:
                        last_card_recognition_time = now

                        print(f"\n[{time.strftime('%H:%M:%S')}] === РАСПОЗНАВАНИЕ КАРТ ===")

                        hero_cards = self.card_recognizer.recognize_hero_cards(frame)

                        if hero_cards and len(hero_cards) > 0 and hero_cards[0] != 'unknown':
                            self.player_hole_cards['hero'] = hero_cards
                            print(f"[✓] HERO CARDS: {hero_cards}")

                            # Собираем confidence
                            hero_cards_confidence = {}
                            if hasattr(self.card_recognizer, 'card_cache'):
                                cache_items = list(self.card_recognizer.card_cache.items())
                                for i, card in enumerate(hero_cards):
                                    if i < len(cache_items):
                                        cache_name, cached_pred = cache_items[i]
                                        hero_cards_confidence[card] = cached_pred.conf
                                        print(f"  {card}: {cached_pred.conf:.3f}")

                            # **ПОЛУЧАЕМ РЕКОМЕНДАЦИЮ МОДЕЛИ**
                            hero_position = self.get_hero_position()
                            print(f"  Position: {hero_position}")

                            if self.enable_decisions and current_phase == 'preflop':
                                rec = self.get_preflop_recommendation('hero')
                                if rec:
                                    print(f"  [MODEL] Action: {rec.get('action', 'N/A')}")
                                    print(f"  [MODEL] Hand Strength: {rec.get('hand_strength', 'N/A')}")
                                    print(f"  [MODEL] Confidence: {rec.get('confidence', 'N/A')}")
                            else:
                                rec = None

                            # Обновляем Dash
                            if self.dash_app:
                                self.dash_app.update_state(
                                    hero_cards=hero_cards,
                                    hero_cards_confidence=hero_cards_confidence,
                                    hero_position=hero_position,
                                    hero_recommendation=rec,
                                    board_cards=self.current_board_cards,
                                    current_phase=current_phase,
                                    player_stacks=getattr(self.stack_manager, 'player_stacks', {}),
                                    fps=self.fps
                                )
                                if rec:
                                    self.dash_app.add_action('hero', rec.get('action', 'UNKNOWN'), 1.0,
                                                             model_action=rec.get('action'))
                        else:
                            print(f"[✗] Карты не найдены или неизвестны")

                    self.last_phase = current_phase
                    self.current_board_cards = vision_data['board'].get('cards', [])

                    # --- ОБРАБОТКА СТАВОК ---
                    self.action_processor.process_pending_bets(frame, current_phase)

                    # --- ОБРАБОТКА БАННЕРОВ ---
                    current_banners = vision_data['players']
                    player_order = self.config.get('PLAYER_ORDER', [])
                    players_cfg_list = self.config.get('PLAYERS_CFG', [])

                    for player_id, player_info in current_banners.items():
                        current_label = player_info.get('label', 'NONE')
                        previous_label = previous_banners.get(player_id, 'NONE')

                        if previous_label == 'NONE' and current_label != 'NONE':
                            current_time = time.time()
                            last_time = last_action_time.get(player_id, 0)

                            if (current_time - last_time) > 0.5:
                                last_action_time[player_id] = current_time

                                try:
                                    idx = player_order.index(player_id)
                                    player_cfg = players_cfg_list[idx]
                                except (ValueError, IndexError):
                                    continue

                                confidence = player_info.get('confidence', 0.0)

                                if current_label not in self.action_processor.no_bet_actions:
                                    self.action_processor.add_action_with_bet(
                                        player_id, current_label,
                                        confidence, ""
                                    )
                                else:
                                    self.action_processor.emit_action_without_bet(
                                        player_id, current_label,
                                        confidence, ""
                                    )

                                if self.dash_app:
                                    self.dash_app.add_action(player_id, current_label, confidence)

                    previous_banners = {pid: p.get('label', 'NONE') for pid, p in current_banners.items()}

                    # --- БОРД ---
                    current_board_cards = vision_data['board']['cards']
                    if current_board_cards != previous_board_cards:
                        if len(current_board_cards) > len(previous_board_cards):
                            new_cards = current_board_cards[len(previous_board_cards):]
                            print(f"[{time.strftime('%H:%M:%S')}] BOARD: +{new_cards}")
                        elif len(current_board_cards) < len(previous_board_cards):
                            print(f"[{time.strftime('%H:%M:%S')}] BOARD RESET")
                    previous_board_cards = current_board_cards

                    # --- ПОСТОЯННОЕ ОБНОВЛЕНИЕ DASH ---
                    if self.dash_app and self.enable_decisions:
                        hero_rec = None
                        if current_phase == 'preflop' and 'hero' in self.player_hole_cards:
                            hero_rec = self.get_preflop_recommendation('hero')
                        elif current_phase in ['flop', 'turn', 'river'] and 'hero' in self.player_hole_cards:
                            hero_rec = self.get_postflop_recommendation('hero', pot_size=0, call_amount=0)

                        self.dash_app.update_state(
                            hero_cards=self.player_hole_cards.get('hero', []),
                            hero_position=self.get_hero_position(),
                            hero_recommendation=hero_rec,
                            board_cards=self.current_board_cards,
                            current_phase=current_phase,
                            player_stacks=getattr(self.stack_manager, 'player_stacks', {}),
                            fps=self.fps
                        )

                    # Update state
                    self.state_manager.update_vision_data(vision_data)

                    # FPS
                    now = time.time()
                    dt = now - self.last_time
                    self.last_time = now
                    if dt > 0:
                        self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

                    self.frame_count += 1

                    if frame_delay > 0:
                        time.sleep(frame_delay)

                else:
                    time.sleep(0.5)

        except KeyboardInterrupt:
            print("\n[INFO] Прервано пользователем")
        except Exception as e:
            print(f"\n[ERR] Критическая ошибка: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.shutdown()

    def shutdown(self):
        """Завершение"""
        print("\n" + "=" * 60)
        print("ЗАВЕРШЕНИЕ")
        print("=" * 60)

        self.running = False

        if self.analytics:
            self.analytics.print_stats()

        stats = self.json_logger.get_stats()
        print(f"\nЛогирование:")
        print(f"  События: {stats['events_logged']}")
        print(f"  Обработано кадров: {self.frame_count}")
        print(f"  Средний FPS: {self.fps:.1f}")
        print(f"  Путь сессии: {self.json_logger.get_session_path()}")
        print("\n" + "=" * 60)

    def get_state(self):
        """Получить состояние"""
        return self.state_manager.get_state()

    def get_decision_api(self):
        """Получить Decision API"""
        return self.decision_api
