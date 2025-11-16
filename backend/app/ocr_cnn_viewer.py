import re
from typing import Dict, Tuple, Optional, List
import cv2
import mss
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from backend.app.vision.config import config_loader

DISPLAY_SCALE = 0.8
UPSCALE_FX    = 1.6

OCR_FRAME_SKIP = 3  # OCR делаем раз в N кадров
ROI_DIFF_THR = 5.0  # Порог для сравнения изменений ROI

if not torch.cuda.is_available():
    raise SystemExit("[ERR] CUDA недоступна. Установи PyTorch с поддержкой CUDA.")
torch.backends.cudnn.benchmark = True

def crop(bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = rect
    H, W = bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return bgr[0:1, 0:1].copy()
    return bgr[y1:y2, x1:x2].copy()

def put_label(img, text: str, org, color=(40, 220, 40)):
    fs = 0.6
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    x, y = org
    pad = 4
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + pad), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)

def parse_number(text: str) -> Optional[float]:
    if not text:
        return None
    t = text.replace('\u00A0', ' ').strip()
    t = t.translate(str.maketrans({'O':'0','o':'0','S':'5','$':'5','I':'1','l':'1','|':'1'}))
    t = re.sub(r'\s*[БbB]{1}[БbB]{1}\s*', '', t, flags=re.IGNORECASE)
    m = re.search(r'([0-9]+(?:[\,\.][0-9]+)?)', t)
    if not m:
        return None
    raw = m.group(1).replace(',', '.')
    try:
        return float(raw)
    except Exception:
        return None

class EZGPU:
    def __init__(self):
        import easyocr
        self.reader = easyocr.Reader(['en'], gpu=True)
    def read(self, roi_bgr: np.ndarray) -> Optional[float]:
        if UPSCALE_FX != 1.0:
            roi_bgr = cv2.resize(roi_bgr, None, fx=UPSCALE_FX, fy=UPSCALE_FX, interpolation=cv2.INTER_CUBIC)
        texts = self.reader.readtext(roi_bgr, detail=0, paragraph=False)
        raw = " ".join(texts) if texts else ""
        return parse_number(raw)

def roi_diff(prev, now):
    if prev is None or now is None or prev.shape != now.shape:
        return np.inf
    return np.mean(np.abs(prev.astype(np.float32) - now.astype(np.float32)))

def main():
    cfg = config_loader.load_all_configs()
    monitor_index = int(cfg.get("MONITOR_INDEX", 1))

    bank_items = []
    if isinstance(cfg.get("BANK_ZONES"), dict):
        for name in ("bank", "preflop_bank"):
            r = cfg["BANK_ZONES"].get(name)
            if r:
                bank_items.append((name, (int(r[0]), int(r[1]), int(r[2]), int(r[3]))))

    player_items = []
    for i, p in enumerate(cfg.get("PLAYERS_CFG", []), start=1):
        if p.get("stack"):
            x1, y1, x2, y2 = p["stack"]
            player_items.append((f"P{i} stack", (int(x1), int(y1), int(x2), int(y2))))
        if p.get("bet"):
            x1, y1, x2, y2 = p["bet"]
            player_items.append((f"P{i} bet", (int(x1), int(y1), int(x2), int(y2))))

    ocr = EZGPU()
    paused = False

    # кеш ROI + результатов OCR
    roi_cache = {}
    ocr_cache = {}

    with mss.mss() as sct, ThreadPoolExecutor(max_workers=4) as pool:
        mons = sct.monitors
        if monitor_index >= len(mons):
            print(f"[ERR] MONITOR_INDEX={monitor_index} недоступен; есть 0..{len(mons)-1}")
            return
        mon = mons[monitor_index]
        print(f"[INFO] Захват монитора #{monitor_index}: {mon}")
        print(f"[INFO] CUDA available: {torch.cuda.is_available()}")

        frame_idx = 0
        while True:
            if not paused:
                frame = np.array(sct.grab(mon))
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                zones = bank_items + player_items
                results = {}

                # используем кеш, перезапускаем OCR только если ROI изменился сильно, либо один раз в N кадров
                future_tasks = {}
                for label, rect in zones:
                    roi = crop(bgr, rect)
                    prev_roi = roi_cache.get(label)
                    diff = roi_diff(prev_roi, roi)
                    roi_cache[label] = roi
                    use_cache = diff < ROI_DIFF_THR and label in ocr_cache and frame_idx % OCR_FRAME_SKIP != 0
                    if not use_cache:
                        # асинхронно OCR
                        future_tasks[label] = pool.submit(ocr.read, roi)
                    else:
                        results[label] = ocr_cache[label]

                # дождёмся OCR
                for label, f in future_tasks.items():
                    val = f.result(timeout=0.7)
                    ocr_cache[label] = val
                    results[label] = val

                # рисуем
                for name, rect in bank_items:
                    val = results.get(name)
                    label_out = f"{name}: {val:.2f}" if val is not None else f"{name}: ?"
                    put_label(bgr, label_out, (rect[0], rect[1] - 6), (60, 200, 255))
                    cv2.rectangle(bgr, (rect[0], rect[1]), (rect[2], rect[3]), (60, 200, 255), 1)

                for label, rect in player_items:
                    val = results.get(label)
                    label_out = f"{label}: {val:.2f}" if val is not None else f"{label}: ?"
                    put_label(bgr, label_out, (rect[0], rect[1] - 6), (40, 220, 40))
                    cv2.rectangle(bgr, (rect[0], rect[1]), (rect[2], rect[3]), (40, 220, 40), 1)

                disp = cv2.resize(bgr, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
                cv2.imshow("OCR Digits (GPU, simple)", disp)
                frame_idx += 1

            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('p'):
                paused = not paused

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
