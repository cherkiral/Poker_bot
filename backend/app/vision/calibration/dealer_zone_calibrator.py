# -*- coding: utf-8 -*-
"""
КАЛИБРОВКА ПОЗИЦИЙ ДИЛЕРСКОЙ ФИШКИ (с выделением прямоугольника)
- Проходит по скриншотам в SCREENSHOTS_DIR
- Выделяешь мышкой прямоугольник вокруг дилерской фишки
- Сохраняет в dealer_positions.json с форматом: {"zone": "name", "x1": ..., "y1": ..., "x2": ..., "y2": ...}
"""

import os
import cv2
import json
import glob

# ==== НАСТРОЙКИ ====
SCREENSHOTS_DIR = r"D:\Code\Poker_bot\screenshots"
CONFIG_PATH = r"D:\Code\Poker_bot\backend\app\vision\config\dealer_positions.json"
WINDOW_NAME = "Dealer Positions Calibrator"
SHOW_SCALE = 0.7

os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)


# ==== ВСПОМОГАТЕЛЬНЫЕ ====
def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    return {"dealer_positions": []}
                return json.loads(content)
        except (json.JSONDecodeError, ValueError):
            print("⚠️ Файл повреждён, начинаем с нуля")
            return {"dealer_positions": []}
    return {"dealer_positions": []}


def save_config(data):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"💾 Сохранено в {CONFIG_PATH}")


# ==== ОТРИСОВКА ЗОН ====
def draw_dealer_zones(frame, positions):
    """Рисует все сохранённые позиции дилера (поддержка обоих форматов)"""
    for pos in positions:
        zone_name = str(pos.get("zone", "dealer"))

        # Новый формат: x1, y1, x2, y2
        if all(k in pos for k in ("x1", "y1", "x2", "y2")):
            x1, y1 = int(pos["x1"]), int(pos["y1"])
            x2, y2 = int(pos["x2"]), int(pos["y2"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
            cv2.putText(frame, zone_name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
        # Старый формат: x, y (центр)
        elif "x" in pos and "y" in pos:
            x, y = int(pos["x"]), int(pos["y"])
            cv2.circle(frame, (x, y), 8, (255, 100, 100), -1)
            cv2.circle(frame, (x, y), 10, (255, 100, 100), 2)
            cv2.putText(frame, zone_name, (x + 15, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 2)

    return frame


# ==== ОСНОВНАЯ ЛОГИКА ====
def calibrate_dealer_positions():
    images = sorted(glob.glob(os.path.join(SCREENSHOTS_DIR, "*.png")))
    if not images:
        print("❌ Нет скриншотов в папке:", SCREENSHOTS_DIR)
        return

    config = load_config()
    positions = config.get("dealer_positions", [])

    current_index = 0
    current_zone_name = None
    drawing = False
    start_point = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    def mouse_handler(event, x, y, flags, param):
        nonlocal drawing, start_point, current_zone_name, frame, positions

        scale = 1 / SHOW_SCALE
        x = int(x * scale)
        y = int(y * scale)

        if event == cv2.EVENT_LBUTTONDOWN and current_zone_name:
            drawing = True
            start_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            temp = frame.copy()
            cv2.rectangle(temp, start_point, (x, y), (0, 255, 0), 2)
            preview = cv2.resize(temp, (int(temp.shape[1] * SHOW_SCALE),
                                        int(temp.shape[0] * SHOW_SCALE)))
            cv2.imshow(WINDOW_NAME, preview)
        elif event == cv2.EVENT_LBUTTONUP and current_zone_name:
            drawing = False
            x1, y1 = start_point
            x2, y2 = x, y

            # Нормализуем координаты
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)

            # Добавляем или обновляем позицию
            existing = next((p for p in positions if p.get("zone") == current_zone_name), None)
            if existing:
                existing["x1"] = x1
                existing["y1"] = y1
                existing["x2"] = x2
                existing["y2"] = y2
                print(f"♻️ Обновлена позиция '{current_zone_name}': ({x1}, {y1}, {x2}, {y2})")
            else:
                positions.append({
                    "zone": current_zone_name,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })
                print(f"✅ Добавлена позиция '{current_zone_name}': ({x1}, {y1}, {x2}, {y2})")

            config["dealer_positions"] = positions
            save_config(config)
            current_zone_name = None

    cv2.setMouseCallback(WINDOW_NAME, mouse_handler)

    while True:
        img_path = images[current_index]
        frame = cv2.imread(img_path)
        if frame is None:
            print("⚠️ Не удалось загрузить", img_path)
            continue

        # Рисуем все сохранённые позиции
        draw_dealer_zones(frame, positions)

        # Информация на экране
        cv2.putText(frame, f"[{current_index + 1}/{len(images)}] {os.path.basename(img_path)}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Позиций дилера: {len(positions)}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        if current_zone_name:
            cv2.putText(frame, f"Разметка: {current_zone_name}",
                        (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            cv2.putText(frame, f"Выдели мышкой прямоугольник вокруг дилерской фишки",
                        (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

        preview = cv2.resize(frame, (int(frame.shape[1] * SHOW_SCALE),
                                     int(frame.shape[0] * SHOW_SCALE)))
        cv2.imshow(WINDOW_NAME, preview)

        key = cv2.waitKey(0) & 0xFF

        # ---- обработка клавиш ----
        if key in [ord('q'), 27]:  # ESC или Q
            print("🛑 Выход.")
            break
        elif key == ord('s'):
            save_config(config)
            print("💾 Конфиг сохранён вручную.")
        elif key in [ord('a'), 2424832]:  # ← или A
            current_index = max(0, current_index - 1)
            print(f"⬅️ Скрин {current_index + 1}/{len(images)}")
        elif key in [ord('d'), 2555904]:  # → или D
            current_index = min(len(images) - 1, current_index + 1)
            print(f"➡️ Скрин {current_index + 1}/{len(images)}")
        elif key == ord('z'):
            zone_input = input("Введите название позиции дилера (например Hero, Player_1, pos_1): ").strip()
            if zone_input:
                current_zone_name = zone_input
                print(f"🟢 Разметка: {current_zone_name}. Выдели мышкой прямоугольник вокруг дилерской фишки.")
        elif key == 8:  # backspace — удалить последнюю
            if positions:
                removed = positions.pop()
                config["dealer_positions"] = positions
                save_config(config)
                print(f"🗑️ Удалена последняя позиция: {removed['zone']}")
            else:
                print("❌ Нет позиций для удаления.")
        elif key == ord('c'):  # Clear all
            confirm = input("Удалить ВСЕ позиции? (y/n): ").strip().lower()
            if confirm == 'y':
                positions = []
                config["dealer_positions"] = positions
                save_config(config)
                print("🗑️ Все позиции удалены.")
        else:
            print("⌨️ Горячие клавиши:")
            print("← / → (или A / D) — переключение между скринами")
            print("Z — ввести название позиции и выделить мышкой прямоугольник")
            print("Backspace — удалить последнюю позицию")
            print("C — удалить ВСЕ позиции")
            print("S — сохранить конфиг")
            print("Q / ESC — выход")

    cv2.destroyAllWindows()


# ==== ЗАПУСК ====
if __name__ == "__main__":
    print("🎯 Разметка позиций дилерской фишки")
    print("=" * 50)
    calibrate_dealer_positions()
    print("✅ Готово!")
