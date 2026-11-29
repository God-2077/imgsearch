"""Configuration loaded from ``.env`` and environment variables."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

ENV_FILENAME = ".env"
IMAGE_DIRS_VAR = "IMGSEARCH_IMAGE_DIRS"
EXCLUDE_DIRS_VAR = "IMGSEARCH_EXCLUDE_DIRS"
INDEX_DIR_VAR = "IMGSEARCH_INDEX_DIR"
MULTI_VALUE_VARS = {IMAGE_DIRS_VAR, EXCLUDE_DIRS_VAR}

_ENV_FILE: Optional[Path] = None
_ENV_LISTS: dict[str, list[str]] = {}


def load_dotenv(path: Optional[Path] = None) -> Optional[Path]:
    """Load ``KEY=VALUE`` pairs from a .env file.

    Existing environment variables always win.  The path can be overridden with
    ``IMGSEARCH_ENV_FILE``; otherwise ``.env`` in the current directory is used.
    Returns the loaded file or None.
    """
    global _ENV_FILE

    _ENV_LISTS.clear()

    if path is None:
        explicit = os.environ.get("IMGSEARCH_ENV_FILE")
        path = Path(explicit).expanduser() if explicit else Path.cwd() / ENV_FILENAME
    path = Path(path)
    if not path.is_file():
        return None

    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return None

    values: dict[str, list[str]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        parsed = _parse_value(value.strip())
        if parsed is None:
            continue
        values.setdefault(key, []).append(parsed)

    for key, items in values.items():
        if key in MULTI_VALUE_VARS:
            if key in os.environ:
                continue
            if len(items) > 1:
                # Repeated lines are treated as atomic paths, so separators in
                # a path name do not split it accidentally.
                _ENV_LISTS[key] = items[:]
                os.environ[key] = "\n".join(items)
            else:
                os.environ[key] = items[0]
        else:
            os.environ.setdefault(key, items[-1])

    _ENV_FILE = path.resolve()
    return _ENV_FILE


def loaded_env_file() -> Optional[Path]:
    return _ENV_FILE


def image_dirs() -> list[Path]:
    """Directories configured in ``IMGSEARCH_IMAGE_DIRS``.

    Entries may be separated by the platform path separator (``:`` on
    Termux/Linux/macOS, ``;`` on Windows), commas, or newlines.  Relative paths
    are resolved against the directory containing the loaded .env file.
    """
    directories: list[Path] = []
    seen: set[str] = set()
    for entry in _env_entries(IMAGE_DIRS_VAR):
        resolved = _resolve(entry)
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        directories.append(resolved)
    return directories


def exclude_dirs() -> list[str]:
    """Directory rules configured in ``IMGSEARCH_EXCLUDE_DIRS``.

    Entries use the same separators as ``IMGSEARCH_IMAGE_DIRS``.  Wildcard
    characters are preserved: absolute rules match absolute paths, rules with
    ``/`` match paths relative to each image root, and bare names match
    directories at any depth.  ``~`` is expanded here; the indexer resolves
    absolute paths and applies the rules.
    """
    rules: list[str] = []
    seen: set[str] = set()
    for entry in _env_entries(EXCLUDE_DIRS_VAR):
        rule = os.path.expanduser(entry)
        if not rule:
            continue
        key = os.path.normcase(rule)
        if key in seen:
            continue
        seen.add(key)
        rules.append(rule)
    return rules


def index_dir() -> Optional[Path]:
    """Default index directory configured in ``IMGSEARCH_INDEX_DIR``."""
    raw = os.environ.get(INDEX_DIR_VAR, "").strip()
    if not raw:
        return None
    value = raw.splitlines()[0].strip()
    return _resolve(value) if value else None


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip())
    except (TypeError, ValueError):
        return default


def _env_entries(name: str) -> list[str]:
    """Split a multi-value environment variable into stripped entries."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []

    atomic = _ENV_LISTS.get(name)
    if atomic is not None:
        # Repeated lines in .env are atomic entries (may contain separators).
        return [item.strip() for item in atomic if item.strip()]

    separator_class = re.escape(os.pathsep + ",")
    entries: list[str] = []
    for line in raw.replace("\r", "").split("\n"):
        entries.extend(
            part.strip()
            for part in re.split(f"[{separator_class}]", line)
            if part.strip()
        )
    return entries


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        base = _ENV_FILE.parent if _ENV_FILE is not None else Path.cwd()
        path = base / path
    return path.resolve()


def _parse_value(value: str) -> Optional[str]:
    if not value:
        return ""
    if value[0] in {"'", '"'}:
        quote = value[0]
        end = value.rfind(quote)
        if end > 0:
            return value[1:end]
        return value[1:]
    # Strip an unquoted inline comment: ``path  # comment``.
    value = re.split(r"\s+#", value, maxsplit=1)[0]
    return value.strip()