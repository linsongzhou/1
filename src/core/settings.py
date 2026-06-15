from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .constants import CONFIG_DIR


DEFAULT_SETTINGS_PATH = CONFIG_DIR / "default_settings.json"


def load_settings(path: str | Path | None = None) -> dict[str, Any]:
    """Load model settings from JSON."""
    target = Path(path) if path else DEFAULT_SETTINGS_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_settings(settings: dict[str, Any], path: str | Path) -> Path:
    """Save model settings to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    return target


def default_settings() -> dict[str, Any]:
    """Return an independent copy of the default parameter dictionary."""
    return deepcopy(load_settings(DEFAULT_SETTINGS_PATH))


def update_nested(settings: dict[str, Any], section: str, key: str, value: Any) -> dict[str, Any]:
    """Update a nested settings value and return the same dictionary."""
    settings.setdefault(section, {})[key] = value
    return settings

