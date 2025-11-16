import os
import json
import cv2
import mss
import numpy as np

# ===== ПУТИ (как просил) =====
BOARD_SLOTS = r"D:/Code/Poker_bot/backend/app/vision/config/card_slots.json"
HAND_ZONES  = r"D:/Code/Poker_bot/backend/app/vision/config/player_cards.json"

# Монитор для mss (1 — первый физический)
MONITOR_INDEX = 1

def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def _norm_rect(p1, p2):
    (x1, y1), (x2, y2) = p1, p2
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

def _draw_rects(frame, rects, color=(0, 255, 255)):
    for r in rects:
        cv2.rectangle(frame, (r["x1"], r["y1"]), (r["x2"], r["y2"]), color, 2)
        if "label" in r:
            cv2.putText(frame, r["label"], (r["x1"], max(0, r["y1"] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

def calibrate_two_hand_zones(save_path: str):
    """
    Калибровка двух зон руки героя: Hero_Left, Hero_Right.
    Сохраняется JSON с абсолютными координатами:
    {
      "zones": [
        {"label": "Hero_Left",  "x1":..., "y1":..., "x2":..., "y2":...},
        {"label": "Hero_Right", "x1":..., "y1":..., "x2":..., "y2":...}
      ]
    }
    """
    labels = ["Hero_Left", "Hero_Right"]
    title = "HAND ZONES — Hero (Left, Right)"
    sct = mss.mss()
    monitor = sct.monitors[MONITOR_INDEX]

    frame = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    base = frame.copy()

    rects = []
    idx = 0
    dragging = False
    p_start = None

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1280, 720)

    def on_mouse(event, x, y, flags, param):
        nonlocal dragging, p_start, frame, idx, rects
        if event == cv2.EVENT_LBUTTONDOWN and idx < len(labels):
            dragging = True
            p_start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            frame = base.copy()
            _draw_rects(frame, rects)
            cv2.rectangle(frame, p_start, (x, y), (0, 255, 0), 2)
        elif event == cv2.EVENT_LBUTTONUP and dragging:
            dragging = False
            x1, y1, x2, y2 = _norm_rect(p_start, (x, y))
            if abs(x2 - x1) > 15 and abs(y2 - y1) > 15:
                rects.append({"label": labels[idx], "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)})
                print(f"✅ {labels[idx]}: {(x1, y1, x2, y2)}")
                idx += 1
            frame = base.copy()
            _draw_rects(frame, rects)

    cv2.setMouseCallback(title, on_mouse)

    print("\n🟢 Режим: HAND ZONES — Hero (Left, Right)")
    print("Рисуй 2 прямоугольника: слева — Hero_Left, затем справа — Hero_Right.")
    print("Backspace — удалить последний, R — сброс, S — сохранить, Q/Esc — отмена.\n")

    while True:
        overlay = frame.copy()
        msg = f"Draw: {labels[idx]} [{idx+1}/2]" if idx < 2 else "Готово: жми S для сохранения"
        cv2.putText(overlay, msg, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow(title, overlay)
        key = cv2.waitKey(10) & 0xFF

        if key in (ord('q'), 27):  # Q/Esc
            rects = []
            break
        elif key == 8 and rects:   # Backspace
            removed = rects.pop()
            idx = max(0, idx - 1)
            print(f"❌ Удалено: {removed['label']} {removed['x1'], removed['y1'], removed['x2'], removed['y2']}")
            frame = base.copy()
            _draw_rects(frame, rects)
        elif key in (ord('r'), ord('R')):
            rects.clear()
            idx = 0
            frame = base.copy()
            print("🔄 Сброс.")
        elif key in (ord('s'), ord('S')):
            if idx == 2 and len(rects) == 2:
                _ensure_dir(save_path)
                data = {"zones": [{"label": r["label"], "x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"]} for r in rects]}
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"💾 Сохранено: {save_path}")
                break
            else:
                print("⛔ Нужно два прямоугольника (Left, Right).")

    cv2.destroyAllWindows()
    return rects

def calibrate_board_slots(save_path: str):
    """
    Калибровка 5 слотов борда: Flop1, Flop2, Flop3, Turn, River.
    Сохраняется JSON с абсолютными координатами:
    {
      "slots": [
        {"slot": "Flop_1", "x1":..., "y1":..., "x2":..., "y2":...},
        ...
        {"slot": "River",  "x1":..., "y1":..., "x2":..., "y2":...}
      ]
    }
    """
    labels = ["Flop_1", "Flop_2", "Flop_3", "Turn", "River"]
    title = "BOARD SLOTS — Flop1, Flop2, Flop3, Turn, River"
    sct = mss.mss()
    monitor = sct.monitors[MONITOR_INDEX]

    frame = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    base = frame.copy()

    rects = []
    idx = 0
    dragging = False
    p_start = None

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1280, 720)

    def on_mouse(event, x, y, flags, param):
        nonlocal dragging, p_start, frame, idx, rects
        if event == cv2.EVENT_LBUTTONDOWN and idx < len(labels):
            dragging = True
            p_start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            frame = base.copy()
            _draw_rects(frame, rects)
            cv2.rectangle(frame, p_start, (x, y), (0, 255, 0), 2)
        elif event == cv2.EVENT_LBUTTONUP and dragging:
            dragging = False
            x1, y1, x2, y2 = _norm_rect(p_start, (x, y))
            if abs(x2 - x1) > 15 and abs(y2 - y1) > 15:
                rects.append({"slot": labels[idx], "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)})
                print(f"✅ {labels[idx]}: {(x1, y1, x2, y2)}")
                idx += 1
            frame = base.copy()
            _draw_rects(frame, rects)

    cv2.setMouseCallback(title, on_mouse)

    print("\n🟢 Режим: BOARD SLOTS — Flop1, Flop2, Flop3, Turn, River")
    print("Рисуй 5 прямоугольников по порядку. Backspace — удалить, R — сброс, S — сохранить, Q/Esc — отмена.\n")

    while True:
        overlay = frame.copy()
        msg = f"Draw: {labels[idx]} [{idx+1}/5]" if idx < 5 else "Готово: жми S для сохранения"
        cv2.putText(overlay, msg, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow(title, overlay)
        key = cv2.waitKey(10) & 0xFF

        if key in (ord('q'), 27):
            rects = []
            break
        elif key == 8 and rects:
            removed = rects.pop()
            idx = max(0, idx - 1)
            print(f"❌ Удалено: {removed['slot']} {removed['x1'], removed['y1'], removed['x2'], removed['y2']}")
            frame = base.copy()
            _draw_rects(frame, rects)
        elif key in (ord('r'), ord('R')):
            rects.clear()
            idx = 0
            frame = base.copy()
            print("🔄 Сброс.")
        elif key in (ord('s'), ord('S')):
            if idx == 5 and len(rects) == 5:
                _ensure_dir(save_path)
                data = {"slots": rects}
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"💾 Сохранено: {save_path}")
                break
            else:
                print("⛔ Нужно пять прямоугольников (Flop1–3, Turn, River).")

    cv2.destroyAllWindows()
    return rects

def main():
    print("🎮 Выбери режим:")
    print("1 — Калибровка HAND_ZONES (две зоны: Hero_Left, Hero_Right)")
    print("2 — Калибровка BOARD_SLOTS (пять слотов борда)")
    mode = input("Введите 1/2: ").strip()

    if mode == "1":
        calibrate_two_hand_zones(HAND_ZONES)
    elif mode == "2":
        calibrate_board_slots(BOARD_SLOTS)
    else:
        print("❌ Неверный ввод.")

if __name__ == "__main__":
    main()
