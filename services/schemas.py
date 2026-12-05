"""Режимы памяти, ход диалога и разбор структурированного ответа."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator


class MemoryMode(str, Enum):
    """Режим памяти одного пользователя."""

    STATELESS = "stateless"
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"

    @property
    def title(self) -> str:
        titles = {
            MemoryMode.STATELESS: "Без памяти",
            MemoryMode.SHORT_TERM: "Краткосрочная память",
            MemoryMode.LONG_TERM: "Долгосрочная память",
        }
        return titles[self]


@dataclass(frozen=True)
class DialogueTurn:
    """Одна успешно обработанная пара «вопрос — ответ»."""

    user_text: str
    assistant_text: str


class StructuredResponse(BaseModel):
    """Ответ модели в режиме долгосрочной памяти."""

    model_config = ConfigDict(extra="ignore")

    theses: list[str]
    message: str

    @field_validator("message")
    @classmethod
    def message_must_be_present(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Текст ответа пуст")
        return cleaned


@dataclass(frozen=True)
class ParseResult:
    """Результат безопасного разбора ответа модели."""

    ok: bool
    message: str | None
    theses: list[str] | None
    error: str | None = None

    @property
    def theses_trusted(self) -> bool:
        return self.ok and self.theses is not None


_FENCE_START = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)


def strip_markdown_fence(text: str) -> str:
    """Удаляет внешнюю Markdown-обёртку ```json ... ```."""

    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    stripped = _FENCE_START.sub("", stripped, count=1)
    if stripped.rstrip().endswith("```"):
        stripped = stripped.rstrip()
        stripped = stripped[: stripped.rfind("```")]
    return stripped.strip()


def _load_json_object(text: str) -> object | None:
    candidate = strip_markdown_fence(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return None


def parse_structured_content(text: str) -> ParseResult:
    """Разбирает JSON ответа. Не использует eval и exec.

    Если основной текст извлечь можно, а тезисы невалидны, возвращает
    сообщение с theses=None: такие тезисы сохранять нельзя.
    """

    if text is None or not str(text).strip():
        return ParseResult(ok=False, message=None, theses=None, error="Пустой ответ")

    payload = _load_json_object(str(text))
    if not isinstance(payload, dict):
        return ParseResult(
            ok=False,
            message=None,
            theses=None,
            error="Ответ не является JSON-объектом",
        )

    try:
        model = StructuredResponse.model_validate(payload)
    except ValidationError:
        raw_message = payload.get("message")
        if isinstance(raw_message, str) and raw_message.strip():
            return ParseResult(
                ok=True,
                message=raw_message.strip(),
                theses=None,
                error="Тезисы не прошли проверку",
            )
        return ParseResult(
            ok=False,
            message=None,
            theses=None,
            error="В ответе нет обязательных полей корректных типов",
        )

    return ParseResult(ok=True, message=model.message, theses=list(model.theses), error=None)
