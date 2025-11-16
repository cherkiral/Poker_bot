import os
import cv2
import glob
import uuid
import time

# ==== НАСТРОЙКИ ====
SCREENSHOTS_DIR = r"D:\Code\Poker_bot\screenshots"
DATASET_DIR = r"D:\Code\Poker_bot\datasets\banners_cls\banners_cls\train"
SHOW_SCALE = 0.75
WINDOW = "Action Zone Labeler"

# ==== КЛАССЫ ====
ACTION_KEYS = {
    ord('1'): "CHECK",
    ord('2'): "CALL",
    ord('3'): "FOLD",
    ord('4'): "BET",
    ord('5'): "RAISE",
    ord('6'): "ALLIN",
    ord('7'): "WIN",
}
HELP_TEXT = "1=CHECK  2=CALL  3=FOLD  4=BET  5=RAISE  6=ALLIN 7=WIN"

# ==== ПАПКИ ====
for name in ACTION_KEYS.values():
    os.makedirs(os.path.join(DATASET_DIR, name), exist_ok=True)


def save_crop(img, rect, action_name):
    """Сохраняем выделенный фрагмент"""
    x1, y1, x2, y2 = rect
    crop = img[y1:y2, x1:x2].copy()
    if crop.size == 0:
        print("⚠️ Пустая зона — пропуск.")
        return
    fname = f"{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}.png"
    out_path = os.path.join(DATASET_DIR, action_name, fname)
    cv2.imwrite(out_path, crop)
    print(f"💾 Сохранено в {action_name}/ → {fname}")


def main():
    imgs = sorted(glob.glob(os.path.join(SCREENSHOTS_DIR, "*.png")))
    if not imgs:
        print("❌ Нет скриншотов в:", SCREENSHOTS_DIR)
        return

    print("🎯 OCR Action Zone Labeler")
    print("Управление:")
    print("  🖱️ Выделяй зону — потом нажми цифру (1–6) для класса")
    print("  ← / → — переключение между скринами")
    print("  Q — выход")
    print(HELP_TEXT)
    print("-" * 60)

    idx = 0
    drawing = False
    start_point = None
    rect = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def mouse_handler(event, x, y, flags, param):
        nonlocal drawing, start_point, rect, frame, img

        # масштабируем координаты обратно в оригинальные
        scale = 1 / SHOW_SCALE
        x = int(x * scale)
        y = int(y * scale)

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_point = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            temp = frame.copy()
            cv2.rectangle(temp, start_point, (x, y), (0, 255, 0), 2)
            preview = cv2.resize(temp, (int(temp.shape[1] * SHOW_SCALE),
                                        int(temp.shape[0] * SHOW_SCALE)))
            cv2.imshow(WINDOW, preview)

        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            x1, y1 = start_point
            x2, y2 = x, y
            rect = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            print(f"✅ Зона выбрана: {rect}")
            print("→ Нажми цифру 1–6, чтобы указать действие.")

    while True:
        img_path = imgs[idx]
        img = cv2.imread(img_path)
        if img is None:
            print("⚠️ Ошибка чтения:", img_path)
            continue

        frame = img.copy()
        cv2.putText(frame, f"[{idx+1}/{len(imgs)}] {os.path.basename(img_path)}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        preview = cv2.resize(frame, (int(frame.shape[1] * SHOW_SCALE),
                                     int(frame.shape[0] * SHOW_SCALE)))
        cv2.imshow(WINDOW, preview)
        cv2.setMouseCallback(WINDOW, mouse_handler)

        key = cv2.waitKey(0) & 0xFF

        if key in [ord('q'), 27]:
            print("🛑 Выход.")
            break
        elif key in [ord('a'), 2424832]:  # ←
            idx = max(0, idx - 1)
        elif key in [ord('d'), 2555904]:  # →
            idx = min(len(imgs) - 1, idx + 1)
        elif key in ACTION_KEYS:
            if rect:
                save_crop(img, rect, ACTION_KEYS[key])
                rect = None
            else:
                print("⚠️ Сначала выдели область.")
        else:
            print(HELP_TEXT)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
