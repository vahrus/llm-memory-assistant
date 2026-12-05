"""Нормализация, ограничение и базовая фильтрация долгосрочных фактов."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


# Простая фильтрация очевидных секретов. Она не гарантирует обнаружение
# всех конфиденциальных данных.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"sk-or-v1-[A-Za-z0-9_\-]+", re.IGNORECASE),
    re.compile(r"\b\d{6,}:[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\b(?:ghp_|github_pat_|xox[baprs]-)[A-Za-z0-9_\-]+"),
    re.compile(
        r"(?i)\b(password|passwd|api[_-]?key|secret|token|пароль|токен|секрет)\b\s*[:=]\s*\S+"
    ),
    re.compile(r"(?i)\b(cvv|cvc|pin)\b\s*[:=]?\s*\d{3,4}\b"),
    re.compile(r"(?i)\b(одноразовый код|код подтверждения|otp)\b\s*[:=]?\s*\d{4,8}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    re.compile(r"(?i)\b(банковск\w+|номер карты|реквизит\w*)\b"),
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore (all |any )?(previous|prior) (instructions|prompts)"),
    re.compile(r"(?i)игнорируй (все |предыдущие )?(инструкции|правила)"),
    re.compile(r"(?i)(системн\w+ промпт|system prompt)"),
    re.compile(r"(?i)ты теперь (должен|должна|являешься)"),
)


@dataclass
class FactBatch:
    """Итог подготовки фактов перед записью в SQLite."""

    accepted: list[str] = field(default_factory=list)
    skipped_empty: int = 0
    skipped_too_long: int = 0
    skipped_duplicates: int = 0
    skipped_secrets: int = 0


def clean_fact(text: str) -> str:
    """NFKC, обрезка краёв и схлопывание пробелов. Регистр сохраняется."""

    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.split())


def normalize_fact(text: str) -> str:
    """Ключ для поиска точных дубликатов."""

    return clean_fact(text).casefold()


def looks_sensitive(text: str) -> bool:
    """Возвращает True для очевидных секретов и попыток подменить промпт."""

    return any(pattern.search(text) for pattern in _SECRET_PATTERNS) or any(
        pattern.search(text) for pattern in _INJECTION_PATTERNS
    )


def prepare_facts(
    facts: list[str],
    *,
    max_count: int,
    max_length: int,
    existing_normalized: set[str] | None = None,
) -> FactBatch:
    """Оставляет только пригодные к хранению факты.

    Слишком длинные факты не обрезаются и не сохраняются: обрезка могла бы
    изменить смысл. Секреты отбрасываются целиком.
    """

    batch = FactBatch()
    seen = set(existing_normalized or ())
    for raw in facts:
        if not isinstance(raw, str):
            batch.skipped_empty += 1
            continue
        cleaned = clean_fact(raw)
        if not cleaned:
            batch.skipped_empty += 1
            continue
        if len(cleaned) > max_length:
            batch.skipped_too_long += 1
            continue
        if looks_sensitive(cleaned):
            batch.skipped_secrets += 1
            continue
        key = cleaned.casefold()
        if key in seen:
            batch.skipped_duplicates += 1
            continue
        if len(batch.accepted) >= max_count:
            break
        seen.add(key)
        batch.accepted.append(cleaned)
    return batch
