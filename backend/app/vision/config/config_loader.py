import json
import os

CONFIG_BASE = r"D:\Code\Poker_bot\backend\app\vision\config"

def load_json(path: str):
    """Безопасная загрузка JSON"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_configs():
    """
    Загружает все конфиги из папки config и возвращает единый словарь cfg.
    """
    # === Основной paths.json ===
    paths = load_json(os.path.join(CONFIG_BASE, "paths.json"))

    # === Загрузка остальных конфигов ===
    card_slots = load_json(paths["BOARD_SLOTS"])["slots"]
    hand_zones = load_json(paths["HAND_ZONES"])["zones"]
    banner_zones = load_json(paths["BANNER_ZONES"])

    ocr_data = load_json(os.path.join(CONFIG_BASE, "ocr_zones.json"))
    dealer_positions = load_json(paths["DEALER_ZONES"])["dealer_positions"]
    players_cfg = ocr_data["players"]
    banks = ocr_data["bank"]


    # === Гибридные параметры (необязательный файл) ===
    hybrid_params_path = os.path.join(CONFIG_BASE, "hybrid_params.json")
    hybrid_params = {}
    if os.path.isfile(hybrid_params_path):
        try:
            hybrid_params = load_json(hybrid_params_path)
        except Exception:
            hybrid_params = {}

    cfg = {
        # базовые настройки
        "MONITOR_INDEX": paths["MONITOR_INDEX"],
        "DELAY": paths["DELAY"],

        # пути к моделям
        "TABLE_MODEL_PATH": paths["TABLE_MODEL_PATH"],
        "CARD_MODEL_PATH": paths["CARD_MODEL_PATH"],
        "BANNER_MODEL_PATH": paths["BANNER_MODEL_PATH"],
        "DEALER_MODEL_PATH": paths["DEALER_MODEL_PATH"],

        # зоны
        "BOARD_SLOTS": card_slots,
        "HAND_ZONES": hand_zones,
        "BANNER_ZONES": banner_zones,
        "DEALER_ZONES": dealer_positions,
        "PLAYERS_CFG": players_cfg,
        "BANK_ZONES": banks,

        # порядок игроков
        "PLAYER_ORDER": paths["PLAYER_ORDER"],

        # параметры гибрида (опционально)
        "HYBRID_PARAMS": hybrid_params,
    }

    print("[CONFIG] Конфиги успешно загружены.")
    return cfg
