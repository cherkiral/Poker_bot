# -*- coding: utf-8 -*-
"""
dash_app.py - Dash приложение для визуализации покера
"""

from typing import Optional, Dict, List
from collections import deque
from threading import Thread
import time

import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objects as go


class DashGameVisualization:
    """Dash приложение для визуализации игры"""

    def __init__(self, port: int = 8050, debug: bool = False):
        """Инициализация"""
        self.port = port
        self.debug = debug

        # Хранилище данных
        self.action_history = deque(maxlen=20)
        self.hero_recommendations = deque(maxlen=50)

        # Текущее состояние
        self.current_state = {
            'hero_cards': [],
            'hero_cards_confidence': {},
            'hero_position': 'UNKNOWN',
            'hero_recommendation': None,
            'board_cards': [],
            'current_phase': 'preflop',
            'player_stacks': {},
            'fps': 0.0
        }

        # Dash app - полная очистка
        self.app = dash.Dash(__name__, suppress_callback_exceptions=True)
        self.app.callback_map = {}  # Очищаем кэш callback'ов

        self.setup_layout()
        self.setup_callbacks()

    def setup_layout(self):
        """Создаёт layout приложения"""
        self.app.layout = html.Div([
            dcc.Interval(id='interval-component', interval=500, n_intervals=0),

            html.Div([
                html.H1("🎰 Poker Bot Analyzer", style={
                    'textAlign': 'center',
                    'color': '#1f77b4',
                    'marginBottom': '30px'
                }),
                html.Hr(),

                # Верхняя строка
                html.Div([
                    # Hero карты и позиция
                    html.Div([
                        html.H3("🃏 HERO HAND", style={'color': '#17a2b8'}),
                        html.Div(id='hero-cards', style={
                            'fontSize': 36,
                            'fontWeight': 'bold',
                            'color': '#28a745',
                            'padding': '20px',
                            'textAlign': 'center',
                            'minHeight': '50px'
                        }),
                        html.Div(id='hero-cards-confidence', style={
                            'fontSize': 12,
                            'color': '#6c757d',
                            'padding': '10px',
                            'textAlign': 'center',
                            'minHeight': '20px'
                        }),
                        html.Div(id='hero-position', style={
                            'fontSize': 18,
                            'color': '#ffc107',
                            'padding': '10px',
                            'textAlign': 'center'
                        }),
                    ], style={
                        'border': '2px solid #17a2b8',
                        'borderRadius': '10px',
                        'padding': '20px',
                        'flex': '1',
                        'backgroundColor': '#f8f9fa'
                    }),

                    # Борд
                    html.Div([
                        html.H3("♠️ COMMUNITY BOARD", style={'color': '#17a2b8'}),
                        html.Div(id='board-cards', style={
                            'fontSize': 28,
                            'fontWeight': 'bold',
                            'color': '#fd7e14',
                            'padding': '20px',
                            'textAlign': 'center',
                            'minHeight': '50px'
                        }),
                        html.Div(id='game-phase', style={
                            'fontSize': 16,
                            'color': '#6c757d',
                            'padding': '10px',
                            'textAlign': 'center'
                        }),
                    ], style={
                        'border': '2px solid #17a2b8',
                        'borderRadius': '10px',
                        'padding': '20px',
                        'flex': '1',
                        'marginLeft': '20px',
                        'marginRight': '20px',
                        'backgroundColor': '#f8f9fa'
                    }),

                    # Рекомендация модели
                    html.Div([
                        html.H3("🤖 MODEL RECOMMENDATION", style={'color': '#17a2b8'}),
                        html.Div(id='recommendation-action', style={
                            'fontSize': 32,
                            'fontWeight': 'bold',
                            'color': '#dc3545',
                            'padding': '20px',
                            'textAlign': 'center',
                            'minHeight': '50px'
                        }),
                        html.Div(id='recommendation-strength', style={
                            'fontSize': 14,
                            'color': '#6c757d',
                            'padding': '10px',
                            'textAlign': 'center'
                        }),
                    ], style={
                        'border': '2px solid #17a2b8',
                        'borderRadius': '10px',
                        'padding': '20px',
                        'flex': '1',
                        'backgroundColor': '#f8f9fa'
                    }),
                ], style={
                    'display': 'flex',
                    'marginBottom': '30px',
                    'gap': '20px'
                }),

                # FPS
                html.Div([
                    html.Span(id='fps-display', style={
                        'fontSize': 18,
                        'color': '#17a2b8',
                        'fontWeight': 'bold'
                    }),
                ], style={
                    'marginBottom': '20px',
                    'padding': '10px',
                    'backgroundColor': '#f8f9fa',
                    'borderRadius': '5px'
                }),

                # Графики
                html.Div([
                    html.Div([
                        html.H3("💰 Player Stacks", style={'color': '#17a2b8'}),
                        dcc.Graph(id='stacks-chart', style={'height': '350px'})
                    ], style={
                        'flex': '1',
                        'backgroundColor': '#f8f9fa',
                        'borderRadius': '10px',
                        'padding': '15px',
                        'marginRight': '20px',
                        'border': '1px solid #dee2e6'
                    }),

                    html.Div([
                        html.H3("📊 Action Distribution", style={'color': '#17a2b8'}),
                        dcc.Graph(id='actions-chart', style={'height': '350px'})
                    ], style={
                        'flex': '1',
                        'backgroundColor': '#f8f9fa',
                        'borderRadius': '10px',
                        'padding': '15px',
                        'border': '1px solid #dee2e6'
                    }),
                ], style={
                    'display': 'flex',
                    'marginBottom': '30px',
                    'gap': '20px'
                }),

                # История действий
                html.Div([
                    html.H3("📝 RECENT ACTIONS", style={'color': '#17a2b8'}),
                    html.Div(id='actions-list', style={
                        'border': '1px solid #dee2e6',
                        'borderRadius': '5px',
                        'padding': '15px',
                        'maxHeight': '400px',
                        'overflowY': 'auto',
                        'backgroundColor': '#f8f9fa'
                    })
                ], style={
                    'marginBottom': '20px',
                    'padding': '15px',
                    'backgroundColor': 'white',
                    'borderRadius': '10px',
                    'border': '1px solid #dee2e6'
                }),

            ], style={
                'maxWidth': '1600px',
                'margin': '0 auto',
                'padding': '20px',
                'fontFamily': 'Arial, sans-serif'
            })
        ], style={
            'backgroundColor': '#f5f5f5',
            'minHeight': '100vh',
            'padding': '20px'
        })

    def setup_callbacks(self):
        """Настраивает callback'и для обновления"""

        @self.app.callback(
            output=[Output('hero-cards', 'children'),
                    Output('hero-cards-confidence', 'children'),
                    Output('hero-position', 'children'),
                    Output('board-cards', 'children'),
                    Output('game-phase', 'children'),
                    Output('recommendation-action', 'children'),
                    Output('recommendation-strength', 'children'),
                    Output('fps-display', 'children'),
                    Output('stacks-chart', 'figure'),
                    Output('actions-chart', 'figure'),
                    Output('actions-list', 'children')],
            inputs=Input('interval-component', 'n_intervals'),
            prevent_initial_call=False
        )
        def update_display(n):
            """Обновляет дисплей"""

            # Карты hero
            hero_cards = ' '.join(self.current_state['hero_cards']) if self.current_state[
                'hero_cards'] else 'Waiting...'
            hero_cards_display = html.Span(hero_cards)

            # Уверенность карт
            confidence_text = ""
            if self.current_state['hero_cards_confidence']:
                conf_parts = []
                for card, conf in self.current_state['hero_cards_confidence'].items():
                    conf_parts.append(f"{card}: {conf:.2f}")
                confidence_text = " | ".join(conf_parts)
            hero_cards_confidence_display = html.Span(confidence_text if confidence_text else "N/A")

            # Позиция hero
            hero_position_display = html.Span(f"Position: {self.current_state['hero_position']}")

            # Борд
            board_cards = ' '.join([c for c in self.current_state['board_cards'] if c != 'not_card']) if \
            self.current_state['board_cards'] else 'Preflop'
            board_cards_display = html.Span(board_cards)

            # Фаза
            phase_display = html.Span(f"Phase: {self.current_state['current_phase'].upper()}")

            # Рекомендация
            rec = self.current_state['hero_recommendation']
            if rec:
                rec_action = rec.get('action', 'N/A')
                rec_strength = rec.get('hand_strength', 'N/A')
            else:
                rec_action = 'WAITING'
                rec_strength = 'N/A'

            recommendation_action = html.Span(rec_action)
            recommendation_strength = html.Span(f"Hand Strength: {rec_strength}")

            # FPS
            fps_display = html.Span(f"⚡ FPS: {self.current_state['fps']:.1f}")

            # Графики
            stacks_fig = self.create_stacks_chart()
            actions_fig = self.create_actions_chart()

            # История действий
            actions_html = self.create_actions_list()

            return [hero_cards_display, hero_cards_confidence_display, hero_position_display,
                    board_cards_display, phase_display, recommendation_action,
                    recommendation_strength, fps_display, stacks_fig, actions_fig, actions_html]

    def create_stacks_chart(self) -> go.Figure:
        """Создаёт график стеков"""
        fig = go.Figure()
        stacks = self.current_state['player_stacks']
        if stacks:
            players = list(stacks.keys())
            values = list(stacks.values())
            colors = ['#ffc107' if p == 'hero' else '#17a2b8' for p in players]
            fig.add_trace(go.Bar(
                x=players, y=values, marker=dict(color=colors),
                text=[f'${v:.0f}' for v in values], textposition='auto',
                name='Stack Size', hovertemplate='<b>%{x}</b><br>Stack: $%{y:.2f}<extra></extra>'
            ))
        fig.update_layout(xaxis_title="Player", yaxis_title="Stack ($)",
                          template='plotly_dark', height=350, margin=dict(l=40, r=40, t=40, b=40), showlegend=False)
        return fig

    def create_actions_chart(self) -> go.Figure:
        """Создаёт график действий"""
        fig = go.Figure()
        if self.action_history:
            actions = {}
            for action in self.action_history:
                act = action.get('action', 'UNKNOWN')
                actions[act] = actions.get(act, 0) + 1
            fig.add_trace(go.Pie(
                labels=list(actions.keys()), values=list(actions.values()), hole=.3,
                marker=dict(colors=['#28a745', '#dc3545', '#ffc107', '#17a2b8', '#fd7e14'])
            ))
        fig.update_layout(template='plotly_dark', height=350, margin=dict(l=0, r=0, t=40, b=0), showlegend=True)
        return fig

    def create_actions_list(self) -> html.Div:
        """Создаёт список действий"""
        actions = []
        for action in list(self.action_history)[-15:]:
            player_id = action.get('player_id', '?')
            act = action.get('action', '?')
            conf = action.get('confidence', 0.0)
            bet = action.get('bet')
            model_action = action.get('model_action')
            action_colors = {'FOLD': '#dc3545', 'CHECK': '#17a2b8', 'CALL': '#ffc107', 'BET': '#28a745',
                             'RAISE': '#fd7e14', 'WIN': '#28a745'}
            action_color = action_colors.get(act, '#6c757d')
            bet_text = f" | Bet: ${bet:.2f}" if bet else ""
            model_text = f" → {model_action}" if model_action else ""
            action_html = html.Div([
                html.Span(f"{player_id}: ", style={'fontWeight': 'bold', 'color': '#17a2b8', 'minWidth': '50px',
                                                   'display': 'inline-block'}),
                html.Span(f"{act}", style={'fontWeight': 'bold', 'color': action_color, 'marginRight': '10px'}),
                html.Span(f"({conf:.2f}){bet_text}", style={'color': '#6c757d', 'fontSize': '12px'}),
                html.Span(model_text, style={'color': '#fd7e14', 'fontWeight': 'bold', 'marginLeft': '10px'}),
            ], style={'padding': '8px 12px', 'borderBottom': '1px solid #dee2e6', 'fontSize': '13px', 'display': 'flex',
                      'alignItems': 'center', 'gap': '5px'})
            actions.append(action_html)
        return actions if actions else [
            html.Div("Waiting for actions...", style={'color': '#6c757d', 'padding': '20px', 'textAlign': 'center'})]

    def update_state(self, **kwargs):
        """Обновляет состояние"""
        self.current_state.update(kwargs)

    def add_action(self, player_id: str, action: str, confidence: float, bet: Optional[float] = None,
                   model_action: Optional[str] = None):
        """Добавляет действие в историю"""
        self.action_history.append({'player_id': player_id, 'action': action, 'confidence': confidence, 'bet': bet,
                                    'model_action': model_action})

    def run(self):
        """Запускает приложение"""
        try:
            self.app.run(debug=False, port=self.port, host='0.0.0.0', use_reloader=False)
        except AttributeError:
            self.app.run_server(debug=False, port=self.port, host='0.0.0.0', use_reloader=False)

    def run_in_thread(self):
        """Запускает в отдельном потоке"""
        thread = Thread(target=self.run, daemon=True)
        thread.start()
        return thread
