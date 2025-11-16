# ДЛЯ КАЛИБРОВКИ ПОЗИЦИЙ НА СТОЛЕ, НАПРИМЕР БАНК, СТАВКИ

import os
import cv2
import json
import glob

# ==== НАСТРОЙКИ ====
SCREENSHOTS_DIR = r"D:\Code\Poker_bot\screenshots"
CONFIG_PATH = r"D:\Code\Poker_bot\backend\app\vision\config\ocr_zones.json"
WINDOW_NAME = "Table Calibrator"
SHOW_SCALE = 0.7

os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)


# ==== ВСПОМОГАТЕЛЬНЫЕ ====
def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_config(data):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved config to {CONFIG_PATH}")


# ==== ОТРИСОВКА ЗОН ====
def draw_zones(frame, data):
    # Общие зоны (банк и т.п.)
    for label, rect in data.get("zones", {}).items():
        x1, y1, x2, y2 = rect
        color = (0, 255, 0) if label != "preflop_pot" else (255, 0, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Hero-зоны (розовый)
    if "hero" in data:
        for key, rect in data["hero"].items():
            if key == "nickname":
                continue
            color = (255, 0, 255) if not key.startswith("nickname_zone") else (180, 0, 180)
            x1, y1, x2, y2 = rect
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"Hero:{key}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Остальные игроки (голубой)
    for p in data.get("players", []):
        nickname = p.get("nickname", f"player_{p['id']}")
        for key, rect in p.items():
            if key in ["id", "nickname"]:
                continue
            x1, y1, x2, y2 = rect
            color = (255, 200, 0) if not key.startswith("nickname_zone") else (200, 150, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{nickname}:{key}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Позиции фишки дилера (жёлтый)
    for name, rect in data.get("dealer_positions", {}).items():
        x1, y1, x2, y2 = rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(frame, f"Dealer:{name}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return frame


# ==== ОСНОВНАЯ ЛОГИКА ====
def calibrate_images(table_mode="8max"):
    images = sorted(glob.glob(os.path.join(SCREENSHOTS_DIR, "*.png")))
    if not images:
        print("❌ Нет скриншотов в папке:", SCREENSHOTS_DIR)
        return

    config = load_config()
    if table_mode not in config:
        config[table_mode] = {"zones": {}, "hero": {}, "players": [], "dealer_positions": []}

    data = config[table_mode]

    if isinstance(data.get("dealer_positions"), list):
        print("⚙️ Обновление структуры dealer_positions → dict")
        new_dict = {}
        for i, rect in enumerate(data["dealer_positions"], start=1):
            new_dict[f"pos_{i}"] = rect
        data["dealer_positions"] = new_dict
        save_config(config)

    current_index = 0
    current_label = None
    drawing = False
    start_point = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    def mouse_handler(event, x, y, flags, param):
        nonlocal drawing, start_point, current_label, frame, data
        # --- гарантируем базовую структуру ---
        if "zones" not in data:
            data["zones"] = {}
        if "hero" not in data:
            data["hero"] = {}
        if "players" not in data:
            data["players"] = []
        if "dealer_positions" not in data:
            data["dealer_positions"] = []

        scale = 1 / SHOW_SCALE
        x = int(x * scale)
        y = int(y * scale)

        if event == cv2.EVENT_LBUTTONDOWN and current_label:
            drawing = True
            start_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            temp = frame.copy()
            cv2.rectangle(temp, start_point, (x, y), (0, 255, 0), 2)
            preview = cv2.resize(temp, (int(temp.shape[1] * SHOW_SCALE),
                                        int(temp.shape[0] * SHOW_SCALE)))
            cv2.imshow(WINDOW_NAME, preview)
        elif event == cv2.EVENT_LBUTTONUP and current_label:
            drawing = False
            x1, y1 = start_point
            x2, y2 = x, y
            rect = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            print(f"✅ Added {current_label}: {rect}")

            # === Hero ===
            if current_label.startswith("hero_"):
                field = current_label.replace("hero_", "")
                if field == "nickname":
                    rect_name = "nickname_zone"  # чтобы не пересекалось с текстовым ником
                else:
                    rect_name = field
                nickname = data["hero"].get("nickname", None)
                if not nickname:
                    nickname = input("Введите никнейм для героя: ").strip() or "Hero"
                    data["hero"]["nickname"] = nickname
                data["hero"][rect_name] = rect

            # === Player ===
            elif current_label.startswith("player_"):
                pid_str = current_label.split("_")[1]
                try:
                    pid = int(pid_str)
                except:
                    print("⚠️ Некорректный ID игрока")
                    return
                field = "_".join(current_label.split("_")[2:])
                if field == "nickname":
                    rect_name = "nickname_zone"
                else:
                    rect_name = field
                nickname = input(f"Введите ник для player_{pid} (Enter если тот же): ").strip()
                player = next((p for p in data["players"] if p["id"] == pid), None)
                if not player:
                    player = {"id": pid, "nickname": nickname or f"player_{pid}"}
                    data["players"].append(player)
                elif nickname:
                    player["nickname"] = nickname
                player[rect_name] = rect

            # === Dealer chip ===
            elif current_label.startswith("dealer_"):
                if "dealer_positions" not in data:
                    data["dealer_positions"] = {}
                dealer_name = current_label.replace("dealer_", "").strip() or f"pos_{len(data['dealer_positions']) + 1}"
                data["dealer_positions"][dealer_name] = rect
                print(f"➕ Added dealer chip for '{dealer_name}' at {rect}")

            # === Общие зоны ===
            else:
                data["zones"][current_label] = rect

            save_config(config)
            print("✅ Зона сохранена. Нажми Z, чтобы выбрать следующую.")
            current_label = None  # авто-сброс

    cv2.setMouseCallback(WINDOW_NAME, mouse_handler)

    while True:
        img_path = images[current_index]
        frame = cv2.imread(img_path)
        if frame is None:
            print("⚠️ Не удалось загрузить", img_path)
            continue

        draw_zones(frame, data)

        cv2.putText(frame, f"[{current_index+1}/{len(images)}] {os.path.basename(img_path)}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if current_label:
            cv2.putText(frame, f"Current: {current_label}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        preview = cv2.resize(frame, (int(frame.shape[1]*SHOW_SCALE),
                                     int(frame.shape[0]*SHOW_SCALE)))
        cv2.imshow(WINDOW_NAME, preview)

        key = cv2.waitKey(0) & 0xFF

        # ---- обработка клавиш ----
        if key in [ord('q'), 27]:  # ESC или Q
            print("🛑 Выход.")
            break
        elif key == ord('s'):
            save_config(config)
            print("💾 Сохранено.")
        elif key in [ord('a'), 2424832]:  # ← или A
            current_index = max(0, current_index - 1)
            print(f"⬅️ {current_index+1}/{len(images)}")
        elif key in [ord('d'), 2555904]:  # → или D
            current_index = min(len(images) - 1, current_index + 1)
            print(f"➡️ {current_index+1}/{len(images)}")
        elif key == ord('z'):
            current_label = input("Введите имя зоны (например hero_stack / player_2_stack / bank / dealer_1): ").strip()
            if current_label:
                print(f"🟢 Marking: {current_label}")
        elif key == 8:  # backspace
            print("❌ Удаление зоны пока не реализовано.")
        else:
            print("⌨️ Горячие клавиши:")
            print("← / → (или A / D) — переключение между скринами")
            print("Z — ввести имя зоны и выделить мышкой")
            print("S — сохранить конфиг")
            print("Q / ESC — выход")

    cv2.destroyAllWindows()


# ==== ЗАПУСК ====
if __name__ == "__main__":
    print("🎯 Разметка столов (Hero + игроки + дилер + никнеймы)")
    print("6 — шестимакс")
    print("8 — восьмимакс")
    mode = input("Введите тип стола (6 или 8): ").strip()
    table_mode = f"{mode}max"
    calibrate_images(table_mode)
