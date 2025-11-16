import os
import cv2
import easyocr
import shutil

# === CONFIG ===
RAW_DIR = r"/backend/app/vision/data/cards_raw"  # исходные кропы (неразмеченные)
DATASET_DIR = r"/backend/app/vision/data/cards_dataset"  # готовый датасет
os.makedirs(DATASET_DIR, exist_ok=True)

VALID_RANKS = ["A", "K", "Q", "J", "T", "9", "8", "7", "6", "5", "4", "3", "2"]
SUIT_MAP = {
    "♠": "S", "♣": "C", "♥": "H", "♦": "D",
    "S": "S", "C": "C", "H": "H", "D": "D"
}

reader = easyocr.Reader(["en"], gpu=False)


# === OCR detection ===
def try_ocr_label(img):
    """Пытается распознать номинал и масть через OCR."""
    result = reader.readtext(img, detail=0)
    if not result:
        return None
    text = "".join(result).upper().replace(" ", "")
    text = text.replace("10", "T")

    rank = None
    suit = None
    for ch in text:
        if ch in VALID_RANKS:
            rank = ch
        if ch in SUIT_MAP:
            suit = SUIT_MAP[ch]

    if rank and suit:
        return f"{rank}{suit}"
    return None


def move_to_folder(label, src_path):
    """Перемещает картинку в соответствующую подпапку датасета."""
    dst_folder = os.path.join(DATASET_DIR, label)
    os.makedirs(dst_folder, exist_ok=True)
    name = os.path.basename(src_path)
    dst_path = os.path.join(dst_folder, name)
    shutil.move(src_path, dst_path)
    print(f"💾 Перемещено: {label} ← {name}")


def main():
    print("🚀 Card Sorter запущен")
    print("Y = подтвердить | N = исправить | X = не карта | Q = выход\n")

    files = [f for f in os.listdir(RAW_DIR)
             if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    for i, fname in enumerate(files, start=1):
        path = os.path.join(RAW_DIR, fname)
        img = cv2.imread(path)
        if img is None:
            continue

        label_guess = try_ocr_label(img)

        # Показ изображения
        disp = img.copy()
        cv2.putText(disp, f"{i}/{len(files)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(
            disp,
            f"OCR: {label_guess or '???'}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255) if label_guess else (0, 0, 255),
            2,
        )
        cv2.imshow("Card Sorter", disp)
        key = cv2.waitKey(0) & 0xFF

        # Выход
        if key in [ord("q"), ord("Q")]:
            print("🛑 Завершено.")
            break

        # Подтвердить OCR
        elif key in [ord("y"), ord("Y")]:
            move_to_folder(label_guess or "not_card", path)

        # Исправить вручную
        elif key in [ord("n"), ord("N")]:
            new_label = input("Введите правильную карту (например AS, 10H, QD): ").upper().strip()
            if new_label:
                move_to_folder(new_label, path)
            else:
                print("⏭ Пропуск.")

        # Не карта
        elif key in [ord("x"), ord("X")]:
            move_to_folder("not_card", path)

        else:
            print("⏭ Пропуск.")

    cv2.destroyAllWindows()
    print("✅ Сортировка завершена.")


if __name__ == "__main__":
    main()
