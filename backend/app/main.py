# -*- coding: utf-8 -*-
"""
main.py (ТОЧКА ВХОДА)

Запуск с решениями: python -m backend.app.main --with-decisions
Запуск без решений: python -m backend.app.main
"""

import sys
from backend.app.poker_bot import PokerBot


def main():
    """Точка входа"""
    enable_decisions = '--with-decisions' in sys.argv

    print("[INIT] Создаю PokerBot...\n")
    try:
        bot = PokerBot(debug_banners=True, enable_decisions=enable_decisions)
        bot.run(fps_limit=30.0, duration=None)
    except Exception as e:
        print(f"[ERR] Ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
