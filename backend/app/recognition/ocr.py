# -*- coding: utf-8 -*-
"""
ocr.py - OCR распознавание и утилиты
"""

from typing import Tuple, Optional
import numpy as np
import easyocr

from backend.app.utils.parsers import parse_number


class OCRReader:
    """Обработчик OCR"""

    def __init__(self, gpu: bool = True):
        """Инициализация OCR модели"""
        self.reader = easyocr.Reader(['en'], gpu=gpu)

    def read_text(self, roi: np.ndarray) -> str:
        """Читает текст из ROI"""
        if roi.size == 0:
            return ""
        try:
            texts = self.reader.readtext(roi, detail=0, paragraph=False)
            return " ".join(texts) if texts else ""
        except Exception:
            return ""

    def read_number(self, roi: np.ndarray) -> Optional[float]:
        """Читает число из ROI"""
        text = self.read_text(roi)
        return parse_number(text)
