"""Загрузка внешних данных проекта и общая нормализация текста.

Лексические данные лежат в ``config/lexicons/*.json``, стартовые записи — в
``config/seed/*.json``. Загрузка fail-fast с кэшированием по пути файла,
чтобы общий конфиг (например, ``retrieval.json``) не читался с диска повторно
при импорте разных модулей.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent
CONFIG_DIR = BASE / "config"
LEXICON_DIR = CONFIG_DIR / "lexicons"
SEED_DIR = CONFIG_DIR / "seed"


def normalize_ru(text: Any) -> str:
    """Нормализует слово/фразу: нижний регистр, ё -> е, схлопывание пробелов."""
    return re.sub(r"\s+", " ", str(text or "").strip().lower().replace("ё", "е"))


@lru_cache(maxsize=32)
def _load_json_cached(path_str: str, kind: str) -> dict[str, Any]:
    path = Path(path_str)
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{kind} не найден: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Ошибка JSON в файле {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{kind} {path} должен быть JSON-объектом")
    return data


def load_config(name: str) -> dict[str, Any]:
    """Читает общий JSON-конфиг из ``config/<name>.json``."""
    return _load_json_cached(str(CONFIG_DIR / f"{name}.json"), "Конфиг")


def load_lexicon(name: str) -> dict[str, Any]:
    """Читает JSON-лексикон из ``config/lexicons/<name>.json``."""
    return _load_json_cached(str(LEXICON_DIR / f"{name}.json"), "Лексикон")


def load_seed(name: str) -> dict[str, Any]:
    """Читает стартовые данные из ``config/seed/<name>.json``."""
    return _load_json_cached(str(SEED_DIR / f"{name}.json"), "Файл сид-данных")


def compile_ignore_case(pattern: str) -> re.Pattern[str]:
    """Компилирует паттерн так же, как прежние константы в коде."""
    return re.compile(pattern, re.IGNORECASE)
