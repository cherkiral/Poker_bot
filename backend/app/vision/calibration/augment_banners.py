# -*- coding: utf-8 -*-
import os
import cv2
import shutil
import random
import numpy as np
from pathlib import Path
from typing import List, Tuple

# ====== НАСТРОЙКИ ======
SOURCE_ROOT = r"D:\Code\Poker_bot\datasets\banners_cls"     # исходник (есть train/ и val/)
TARGET_ROOT = r"D:\Code\Poker_bot\datasets\banners_cls2"    # новый датасет, чтобы не затирать старый
TARGET_COUNT = 300                                          # доводим каждый класс до 300

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Доля «чистых» дубликатов среди добавок (без аугментаций)
DUP_FRACTION = 0.35

# Геометрия (без цветовых правок)
MAX_ROT_DEG = 7.0           # ±7°
SCALE_RANGE = (0.92, 1.10)  # масштаб
SHIFT_FRAC = 0.04           # сдвиг до ±4% размера
PERSPECTIVE_FRAC = 0.02     # «рвём» углы до 2% от размера, невысокая вероятность

# Вероятности включения блоков аугментации
P_GEOM         = 0.90  # геометрия (rot/scale/shift; перспектива реже)
P_PERSPECTIVE  = 0.20
P_BLUR         = 0.30  # размытие
P_SHARPEN      = 0.30  # шарпенинг (unsharp mask)
P_NOISE        = 0.35  # гауссов шум
P_JPEG         = 0.35  # JPEG recompress (имитация потерь)
P_CUTOUT       = 0.25  # маленькая окклюзия
P_MORPH        = 0.20  # erode/dilate 1 шаг

# Параметры интенсивности (бережные)
BLUR_SIGMA_RANGE   = (0.0, 0.8)
NOISE_SIGMA_RANGE  = (2.0, 6.0)   # добавочный шум в [0..255]
UNSHARP_ALPHA      = 1.0          # насколько добавляем «деталь» (маленькое значение)
UNSHARP_BETA       = -0.3
UNSHARP_GAMMA      = 0.0

# Детерминированность (можешь убрать для полной случайности)
random.seed(42)
np.random.seed(42)

# ====== УТИЛИТЫ ======
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS]
    files.sort(key=lambda x: x.name.lower())
    return files

def duplicate_exact(src: Path, dst: Path) -> bool:
    try:
        shutil.copy2(src, dst)
        return True
    except Exception:
        return False

def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return img
    k = max(1, int(sigma * 3) * 2 + 1)
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)

def unsharp_mask(img: np.ndarray) -> np.ndarray:
    # Лёгкий шарпенинг без «подсветки»: dst = alpha*img + beta*blur + gamma
    blur = gaussian_blur(img, 1.0)
    dst = cv2.addWeighted(img, 1.0 - UNSHARP_BETA, blur, UNSHARP_BETA, UNSHARP_GAMMA)
    return dst

def add_gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)

def jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    # Перекодируем в JPEG внутри памяти
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(quality, 60, 95))]
    ok, enc = cv2.imencode('.jpg', img, encode_param)
    if not ok:
        return img
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec if dec is not None else img

def small_cutout(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    ch = max(4, int(0.06 * h))
    cw = max(4, int(0.10 * w))
    y1 = random.randint(0, max(0, h - ch))
    x1 = random.randint(0, max(0, w - cw))
    patch = img[max(0, y1-2):min(h, y1+2), max(0, x1-2):min(w, x1+2)]  # возьмём края для «естественной» заливки
    fill = int(np.mean(patch)) if patch.size > 0 else 127
    img2 = img.copy()
    img2[y1:y1+ch, x1:x1+cw] = fill
    return img2

def morph_once(img: np.ndarray) -> np.ndarray:
    kernel = np.ones((2, 2), np.uint8)
    if random.random() < 0.5:
        return cv2.erode(img, kernel, iterations=1)
    else:
        return cv2.dilate(img, kernel, iterations=1)

def random_geom_transform(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    # поворот + масштаб + сдвиг
    angle = random.uniform(-MAX_ROT_DEG, MAX_ROT_DEG)
    scale = random.uniform(*SCALE_RANGE)
    tx = random.uniform(-SHIFT_FRAC, SHIFT_FRAC) * w
    ty = random.uniform(-SHIFT_FRAC, SHIFT_FRAC) * h
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
    M[:, 2] += [tx, ty]
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # редкая лёгкая перспектива
    if random.random() < P_PERSPECTIVE:
        dx = int(PERSPECTIVE_FRAC * w)
        dy = int(PERSPECTIVE_FRAC * h)
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        dst = np.float32([
            [random.randint(0, dx), random.randint(0, dy)],
            [w - random.randint(0, dx), random.randint(0, dy)],
            [w - random.randint(0, dx), h - random.randint(0, dy)],
            [random.randint(0, dx), h - random.randint(0, dy)],
        ])
        H = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(out, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out

def strong_augment(img: np.ndarray) -> np.ndarray:
    if img is None or img.size == 0:
        return img
    aug = img.copy()

    # 1) Геометрия
    if random.random() < P_GEOM:
        aug = random_geom_transform(aug)

    # 2) Лёгкое размытие / шарпенинг (взаимоисключительно)
    r = random.random()
    if r < P_BLUR:
        sigma = random.uniform(*BLUR_SIGMA_RANGE)
        aug = gaussian_blur(aug, sigma)
    elif r < P_BLUR + P_SHARPEN:
        aug = unsharp_mask(aug)

    # 3) Шум
    if random.random() < P_NOISE:
        sigma = random.uniform(*NOISE_SIGMA_RANGE)
        aug = add_gaussian_noise(aug, sigma)

    # 4) Маленькая окклюзия
    if random.random() < P_CUTOUT:
        aug = small_cutout(aug)

    # 5) Морфология
    if random.random() < P_MORPH:
        aug = morph_once(aug)

    # 6) JPEG-пересохранение
    if random.random() < P_JPEG:
        q = random.randint(70, 92)
        aug = jpeg_compress(aug, q)

    return aug

def write_image(dst: Path, img: np.ndarray) -> bool:
    try:
        return cv2.imwrite(str(dst), img)
    except Exception:
        return False

# ====== ОСНОВНОЙ ЦИКЛ ======
def process_split(split_name: str):
    src_split = Path(SOURCE_ROOT) / split_name
    if not src_split.exists():
        print(f"[WARN] Сплит '{split_name}' не найден: {src_split}")
        return

    dst_split = Path(TARGET_ROOT) / split_name
    ensure_dir(dst_split)

    class_dirs = [p for p in src_split.iterdir() if p.is_dir()]
    if not class_dirs:
        print(f"[WARN] В '{split_name}' нет папок классов.")
        return

    print(f"\n[INFO] === Обработка сплита: {split_name} ===")
    for class_dir in class_dirs:
        cls = class_dir.name
        src_cls = class_dir
        dst_cls = dst_split / cls
        ensure_dir(dst_cls)

        imgs = list_images(src_cls)
        n = len(imgs)
        if n == 0:
            print(f"[SKIP] {split_name}/{cls}: пустая папка.")
            continue

        print(f"[CLASS] {split_name}/{cls}: исходных {n}, целим {TARGET_COUNT}")

        # 1) копируем оригиналы: если n >= TARGET_COUNT — случайные 300
        base = imgs if n <= TARGET_COUNT else random.sample(imgs, TARGET_COUNT)
        copied = 0
        for i, p in enumerate(base, 1):
            dst = dst_cls / f"orig_{i:04d}{p.suffix.lower()}"
            if duplicate_exact(p, dst):
                copied += 1

        # 2) добираем до TARGET_COUNT
        need = max(0, TARGET_COUNT - copied)
        if need > 0:
            aug_needed = need
            # часть — чистые дубли, часть — аугменты
            dup_need = int(DUP_FRACTION * aug_needed)
            aug_need = aug_needed - dup_need

            # Дубликаты
            idx = 1
            while idx <= dup_need:
                p = random.choice(imgs)
                dst = dst_cls / f"dup_{idx:04d}{p.suffix.lower()}"
                if duplicate_exact(p, dst):
                    idx += 1

            # Аугментации
            idx = 1
            tries = 0
            while idx <= aug_need:
                tries += 1
                if tries > aug_need * 20:
                    print("       [WARN] слишком много неудачных попыток — стоп аугментации.")
                    break
                p = random.choice(imgs)
                img = cv2.imread(str(p))
                if img is None:
                    continue
                aug = strong_augment(img)
                dst = dst_cls / f"aug_{idx:04d}.jpg"
                if write_image(dst, aug):
                    idx += 1

        final_count = len(list_images(dst_cls))
        print(f"       -> итог: {final_count} файлов")

    print(f"[DONE] Сплит '{split_name}' готов.")

def main():
    ensure_dir(Path(TARGET_ROOT))
    splits = []
    for name in ("train", "val", "VAL"):
        if (Path(SOURCE_ROOT) / name).exists():
            splits.append(name)
    if not splits:
        print(f"[ERR] В '{SOURCE_ROOT}' нет 'train' или 'val/VAL'.")
        return
    for split in splits:
        process_split(split)
    print("\n[ALL DONE] Датасет собран в:", TARGET_ROOT)

if __name__ == "__main__":
    main()
