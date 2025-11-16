# -*- coding: utf-8 -*-
import multiprocessing as mp

def main():
    from ultralytics import YOLO

    DATA_DIR = r"D:\Code\Poker_bot\datasets\banners_cls2"

    # Старт с ImageNet-бэкбона (обычно точнее, чем полностью с нуля)
    model = YOLO("yolov8n-cls.pt")  # или "yolov8s-cls.pt" при желании

    model.train(
        data=DATA_DIR,
        epochs=25,
        imgsz=224,
        batch=-1,          # авто-батч под 3060 Ti
        device=0,
        workers=0,         # <-- ключ для Windows, чтобы не плодить процессы
        optimizer="AdamW",
        lr0=1e-3,
        patience=10,
        project=r"D:\Code\Poker_bot\runs\classify",
        name="train_banners_scratch",
        pretrained=True,   # True для .pt (ImageNet), игнорируется для .yaml
    )

if __name__ == "__main__":
    mp.freeze_support()    # важно на Windows
    main()
