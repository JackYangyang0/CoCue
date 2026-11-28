"""Read legacy label paths and status values alongside the English catalog."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# Input aliases for archived runs and the original annotation workbook.
UNFINISHED_LABELS = {"", "unknown", "incomplete", "none", "null", "\u672a\u77e5", "\u672a\u5b8c\u6210"}
LEVEL_NAMES = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
_LEGACY_LEVELS = {"\u4f4e": 1, "\u4e2d": 2, "\u9ad8": 3, "\u6781\u9ad8": 4}
_COMPONENT_ALIASES = {
    "\u6295\u8d44\u8005\u5f00\u6237\u4fe1\u606f": "\u6295\u8d44\u8005\u5f00\u6237/\u8d26\u6237\u4fe1\u606f",
    "\u6295\u8d44\u8005\u8d26\u6237\u4fe1\u606f": "\u6295\u8d44\u8005\u5f00\u6237/\u8d26\u6237\u4fe1\u606f",
    "\u6295\u8d44\u8005\u4fe1\u7528\u4fe1\u606f": "\u6295\u8d44\u8005\u4fe1\u7528",
}


@lru_cache(maxsize=1)
def legacy_paths() -> dict[str, str]:
    path = Path(__file__).resolve().parents[1] / "data" / "legacy_classification_paths.json"
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_path(value: object) -> str:
    text = "" if value is None else str(value).strip()
    parts = [part.strip() for part in re.split(r"[-\u2014\u2013\uff0d>\uff1e|\uff5c]+", text)]
    path = "-".join(_COMPONENT_ALIASES.get(part, part) for part in parts if part)
    return legacy_paths().get(path, path)


def security_level(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and int(value) == value:
        return int(value)
    text = str(value).strip()
    if text in _LEGACY_LEVELS:
        return _LEGACY_LEVELS[text]
    for level, name in LEVEL_NAMES.items():
        if text.casefold() == name.casefold():
            return level
    match = re.search(r"[1-4]", text)
    return int(match.group()) if match else None
