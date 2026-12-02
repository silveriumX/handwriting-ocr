"""Local personal vocabulary and learned OCR corrections."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tempfile

try:
    import fcntl
except ImportError:  # Windows fallback
    fcntl = None

ROOT = Path(__file__).resolve().parent
DEFAULT_CORRECTIONS = ROOT / "glossary/corrections.json"
SENSITIVE = re.compile(
    r"парол|секрет|токен|реквизит|номер\s+карт|seed|private.key|api[ _-]?key|"
    r"password|credential|bearer|oauth|https?://|@|[=:]|(?:\d[\s-]*){6}|[A-Za-z0-9_-]{22,}",
    re.IGNORECASE,
)
LABEL = re.compile(r"[\w .()&+/№-]{1,70}\Z")


def safe_label(value):
    return (
        isinstance(value, str)
        and bool(value.strip())
        and bool(LABEL.fullmatch(value))
        and not SENSITIVE.search(value)
    )


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def lock_for(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    fd = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def read_corrections(path=DEFAULT_CORRECTIONS):
    path = Path(path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("corrections"), list):
        items = raw["corrections"]
    elif isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = [{"before": key, "after": value} for key, value in raw.items()]
    else:
        raise ValueError("Некорректный формат файла словаря правок")
    rows = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Каждая правка должна быть объектом")
        before = str(item.get("before", "")).strip()
        after = str(item.get("after", "")).strip()
        note = str(item.get("note", "")).strip()
        if before and after:
            rows.append({"before": before, "after": after, "note": note})
    return rows


def correction_pairs(path=DEFAULT_CORRECTIONS):
    pairs = {}
    for row in read_corrections(path):
        pairs[row["before"]] = row["after"]
    return pairs


def learn(before, after, note="", path=DEFAULT_CORRECTIONS):
    before = " ".join(before.split())
    after = " ".join(after.split())
    note = " ".join(note.split())
    if not (safe_label(before) and safe_label(after)):
        raise ValueError("Правка должна быть обычным словом или фразой без секретов и ссылок")
    if note and not safe_label(note):
        raise ValueError("Заметка должна быть короткой и без секретов")
    path = Path(path)
    with lock_for(path):
        rows = [row for row in read_corrections(path) if row["before"].casefold() != before.casefold()]
        rows.append({"before": before, "after": after, "note": note})
        atomic_json(path, {"corrections": rows})
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return rows


def apply_pairs(text, pairs):
    for before, after in sorted(pairs.items(), key=lambda item: -len(item[0])):
        pattern = r"(?<!\w)" + re.escape(before) + r"(?!\w)"
        text = re.sub(pattern, lambda _: after, text, flags=re.IGNORECASE)
    return text


def context(pairs):
    if not pairs:
        return {}
    return {
        "learned_corrections": pairs,
        "terms": sorted(set(pairs.values()), key=str.casefold),
    }
