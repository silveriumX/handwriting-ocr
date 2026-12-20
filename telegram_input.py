"""Resolve the exact source photos for a Дворецкий Telegram request."""
import json
from pathlib import Path
import re

JOURNAL = Path.home() / ".bb/butler-recovery"


def photos_for(marker, root=None):
    if not re.fullmatch(r"DVORREQ[0-9a-f]{32}", marker):
        raise ValueError("Неверный маркер исходного сообщения")
    root = root or JOURNAL
    inbox = json.loads((root / "inbox.json").read_text(encoding="utf-8"))
    matches = [
        (key, entry)
        for key, entry in inbox.get("messages", {}).items()
        if entry.get("marker") == marker
    ]
    if len(matches) != 1:
        raise ValueError("Исходное сообщение Telegram не найдено")
    key, entry = matches[0]
    if not key.isdecimal():
        raise ValueError("Неверная запись Telegram")
    media = entry.get("media", {})
    album = entry.get("album") or []
    labels = [f"фото-{index}" for index in range(1, len(album) + 1)] if album else ["сообщение"]
    if not all(label in media for label in labels):
        raise ValueError("Загрузка исходных фото Telegram не завершена")
    folder = (root / "media" / key).resolve()
    paths = [Path(media[label]).resolve() for label in labels]
    if any(path.parent != folder or not path.is_file() for path in paths):
        raise ValueError("Исходные фото Telegram недоступны")
    return paths
