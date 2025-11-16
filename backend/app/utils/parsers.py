# -*- coding: utf-8 -*-
"""
parsers.py - Утилиты для парсинга данных
"""

import re
from typing import Optional


def parse_number(text: str) -> Optional[float]:
    """Парсит число из OCR текста"""
    if not text:
        return None
    t = text.replace('\u00A0', ' ').strip()
    t = t.translate(str.maketrans({'O': '0', 'o': '0', 'S': '5', '$': '5', 'I': '1', 'l': '1', '|': '1'}))
    t = re.sub(r'\s*[БbB]{1}[БbB]{1}\s*', '', t, flags=re.IGNORECASE)
    m = re.search(r'([0-9]+(?:[\,\.][0-9]+)?)', t)
    if not m:
        return None
    raw = m.group(1).replace(',', '.')
    try:
        return float(raw)
    except Exception:
        return None
