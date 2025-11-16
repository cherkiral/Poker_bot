import os
import cv2
import mss
import numpy as np
from datetime import datetime

# ==== НАСТРОЙКИ ====
SAVE_DIR = r"D:\Code\Poker_bot\screenshots"
MONITOR_INDEX = 1
SHOW_SCALE = 0.5

# === СОЗДАЁМ ПАПКУ ДЛЯ СКРИНОВ ===
os.makedirs(SAVE_DIR, exist_ok=True)

sct = mss.mss()
monitor = sct.monitors[MONITOR_INDEX]
cv2.namedWindow("Screen Capture", cv2.WINDOW_NORMAL)

print("🎮 Скриншотер запущен!")
print("🟢 Нажми 'S' чтобы сохранить кадр, 'Q' чтобы выйти.")

counter = 0

while True:
    frame = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    preview = cv2.resize(frame, (int(frame.shape[1]*SHOW_SCALE),
                                 int(frame.shape[0]*SHOW_SCALE)))

    cv2.putText(preview, "Press [S] to save, [Q] to quit",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Screen Capture", preview)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(SAVE_DIR, f"table_{timestamp}.png")
        cv2.imwrite(filename, frame)
        counter += 1
        print(f"💾 Сохранён скриншот №{counter}: {filename}")
    elif key == ord('q'):
        print("🛑 Завершение.")
        break

cv2.destroyAllWindows()
