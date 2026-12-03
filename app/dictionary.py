"""Custom vocabulary hints (initial_prompt) and post-transcription replacements.

The dictionary lives in a plain JSON file (`~/.config/whisper-service/dictionary.json`
by default, overridable via `WHISPER_DICTIONARY_PATH`) so users can edit it either
through the HTTP API (`GET/PUT /dictionary`) or directly in any editor.

Reads are cached by `(mtime_ns, size)`, so manual edits take effect on the next
dictation without restarting the service, and every write is atomic via a
sibling temporary file + `os.replace`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

log = logging.getLogger(__name__)

DEFAULT_DICTIONARY_PATH = Path.home() / ".config" / "whisper-service" / "dictionary.json"

MAX_WORDS = 500
MAX_REPLACEMENTS = 500
MAX_ENTRY_LENGTH = 200


class DictionaryValidationError(ValueError):
    """Raised when a dictionary payload violates size or length bounds."""


@dataclass(frozen=True)
class DictionaryData:
    words: tuple[str, ...] = ()
    replacements: tuple[tuple[str, str], ...] = ()

    @classmethod
    def normalize(
        cls,
        words: Sequence[str] = (),
        replacements: Mapping[str, str] | None = None,
    ) -> "DictionaryData":
        clean_words: list[str] = []
        seen_words: set[str] = set()
        for raw in words:
            word = raw.strip()
            if not word:
                continue
            if len(word) > MAX_ENTRY_LENGTH:
                raise DictionaryValidationError(f"word exceeds {MAX_ENTRY_LENGTH} characters")
            key = word.casefold()
            if key in seen_words:
                continue
            seen_words.add(key)
            clean_words.append(word)

        if len(clean_words) > MAX_WORDS:
            raise DictionaryValidationError(f"at most {MAX_WORDS} words are allowed")

        # Keep insertion order, case-insensitive deduplication where later entries win.
        clean_rep_map: dict[str, tuple[str, str]] = {}
        if replacements:
            for raw_k, raw_v in replacements.items():
                k = raw_k.strip()
                v = raw_v.strip()
                if not k or not v:
                    continue
                if len(k) > MAX_ENTRY_LENGTH or len(v) > MAX_ENTRY_LENGTH:
                    raise DictionaryValidationError(
                        f"replacement entry exceeds {MAX_ENTRY_LENGTH} characters"
                    )
                clean_rep_map[k.casefold()] = (k, v)

        if len(clean_rep_map) > MAX_REPLACEMENTS:
            raise DictionaryValidationError(
                f"at most {MAX_REPLACEMENTS} replacements are allowed"
            )

        return cls(
            words=tuple(clean_words),
            replacements=tuple(clean_rep_map.values()),
        )

    def initial_prompt(self) -> Optional[str]:
        if not self.words:
            return None
        return ", ".join(self.words)

    def apply_replacements(self, text: str) -> str:
        if not text or not self.replacements:
            return text
        # Apply longer source phrases first so e.g. "super base cloud" beats "super base".
        ordered = sorted(self.replacements, key=lambda pair: len(pair[0]), reverse=True)
        out = text
        for src, dst in ordered:
            pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=re.IGNORECASE)
            out = pattern.sub(lambda _match, replacement=dst: replacement, out)
        return out

    def to_dict(self) -> dict:
        return {
            "words": list(self.words),
            "replacements": dict(self.replacements),
        }


class DictionaryStore:
    """Thread-safe JSON-backed (or in-memory when `path=None`) dictionary store."""

    def __init__(self, path: Optional[Path] = None):
        self._path = path
        self._lock = threading.Lock()
        self._cached_data = DictionaryData()
        self._cached_stat: Optional[tuple[int, int]] = None

    @property
    def path(self) -> Optional[Path]:
        return self._path

    def load(self) -> DictionaryData:
        with self._lock:
            if self._path is None:
                return self._cached_data
            try:
                st = self._path.stat()
            except FileNotFoundError:
                self._cached_stat = None
                self._cached_data = DictionaryData()
                return self._cached_data
            except OSError:
                log.warning("could not stat dictionary at %s", self._path, exc_info=True)
                return self._cached_data

            sig = (st.st_mtime_ns, st.st_size)
            if sig == self._cached_stat:
                return self._cached_data

            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("dictionary root must be a JSON object")
                raw_words = raw.get("words", [])
                raw_reps = raw.get("replacements", {})
                if not isinstance(raw_words, list) or not all(isinstance(w, str) for w in raw_words):
                    raise ValueError("dictionary 'words' must be a list of strings")
                if not isinstance(raw_reps, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in raw_reps.items()
                ):
                    raise ValueError("dictionary 'replacements' must be an object of strings")
                data = DictionaryData.normalize(raw_words, raw_reps)
            except Exception:
                log.warning("ignoring malformed dictionary file %s", self._path, exc_info=True)
                self._cached_stat = sig
                self._cached_data = DictionaryData()
                return self._cached_data

            self._cached_stat = sig
            self._cached_data = data
            return data

    def save(self, data: DictionaryData) -> DictionaryData:
        normalized = DictionaryData.normalize(data.words, dict(data.replacements))
        with self._lock:
            if self._path is None:
                self._cached_data = normalized
                return normalized

            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(normalized.to_dict(), ensure_ascii=False, indent=2) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=".dictionary-",
                suffix=".tmp",
                dir=str(self._path.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, self._path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

            st = self._path.stat()
            self._cached_stat = (st.st_mtime_ns, st.st_size)
            self._cached_data = normalized
            return normalized
