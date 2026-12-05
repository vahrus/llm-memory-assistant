"""Загрузка и проверка конфигурации приложения."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from services.schemas import MemoryMode

TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}
LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class ConfigError(Exception):
    """Ошибка конфигурации с понятным текстом для запуска."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class Settings(BaseModel):
    """Проверенные настройки приложения."""

    model_config = ConfigDict(extra="ignore")

    telegram_bot_token: str = ""
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_fallback_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    free_only: bool = True
    default_memory_mode: MemoryMode = MemoryMode.LONG_TERM
    database_path: Path = Path("data/memory.db")
    short_term_max_turns: int = Field(default=20, ge=1)
    long_term_max_facts: int = Field(default=50, ge=1)
    max_fact_length: int = Field(default=300, ge=1)
    max_new_facts_per_request: int = Field(default=5, ge=0)
    max_context_chars: int = Field(default=16000, ge=1)
    max_user_message_length: int = Field(default=4000, ge=1)
    max_output_tokens: int = Field(default=2000, ge=1)
    request_timeout: float = Field(default=60, gt=0)
    log_level: str = "INFO"

    @field_validator("openrouter_base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host != "openrouter.ai":
            raise ValueError(
                "OPENROUTER_BASE_URL должен быть https-адресом хоста openrouter.ai"
            )
        return value.strip().rstrip("/")

    @field_validator("openrouter_model", "openrouter_fallback_model")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(char.isspace() for char in cleaned):
            raise ValueError("Идентификатор модели не может быть пустым или содержать пробелы")
        if "," in cleaned or cleaned.startswith("openrouter/auto"):
            raise ValueError("Автоматическая маршрутизация моделей запрещена")
        return cleaned

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in LOG_LEVELS:
            raise ValueError("LOG_LEVEL должен быть одним из DEBUG, INFO, WARNING, ERROR, CRITICAL")
        return normalized

    @field_validator("default_memory_mode", mode="before")
    @classmethod
    def validate_mode(cls, value: Any) -> Any:
        if isinstance(value, MemoryMode):
            return value
        if not isinstance(value, str):
            raise ValueError("DEFAULT_MEMORY_MODE имеет неверный тип")
        cleaned = value.strip().lower()
        try:
            return MemoryMode(cleaned)
        except ValueError as exc:
            raise ValueError(
                "DEFAULT_MEMORY_MODE должен быть stateless, short_term или long_term"
            ) from exc

    @model_validator(mode="after")
    def validate_free_only_models(self) -> Settings:
        if not self.free_only:
            return self
        for name, model in (
            ("OPENROUTER_MODEL", self.openrouter_model),
            ("OPENROUTER_FALLBACK_MODEL", self.openrouter_fallback_model),
        ):
            if not model.endswith(":free"):
                raise ValueError(
                    f"{name} должен заканчиваться на :free, пока FREE_ONLY=true"
                )
        return self


def _parse_bool(name: str, raw: str | None, default: str) -> bool:
    value = default if raw is None or raw.strip() == "" else raw.strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise ConfigError(f"Параметр {name} должен быть булевым значением: true или false.")


def _parse_int(name: str, raw: str | None, default: str) -> int:
    value = default if raw is None or raw.strip() == "" else raw.strip()
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"Параметр {name} должен быть целым числом.") from exc


def _parse_float(name: str, raw: str | None, default: str) -> float:
    value = default if raw is None or raw.strip() == "" else raw.strip()
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"Параметр {name} должен быть числом.") from exc


def load_settings(
    environ: dict[str, str] | None = None,
    env_file: Path | None | str = Path(".env"),
    *,
    require_tokens: bool = False,
) -> Settings:
    """Собирает настройки из окружения.

    Импорт модулей не вызывает эту функцию. Реальные токены нужны только
    при запуске бота (require_tokens=True).
    """

    import os

    if env_file is not None:
        path = Path(env_file)
        if path.exists():
            load_dotenv(path, override=False)

    source = os.environ if environ is None else environ

    def pick(name: str, default: str = "") -> str:
        value = source.get(name)
        if value is None:
            return default
        return value

    try:
        settings = Settings(
            telegram_bot_token=pick("TELEGRAM_BOT_TOKEN").strip(),
            openrouter_api_key=pick("OPENROUTER_API_KEY").strip(),
            openrouter_base_url=pick("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            openrouter_model=pick("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
            openrouter_fallback_model=pick(
                "OPENROUTER_FALLBACK_MODEL",
                "nvidia/nemotron-3-ultra-550b-a55b:free",
            ),
            free_only=_parse_bool("FREE_ONLY", source.get("FREE_ONLY"), "true"),
            default_memory_mode=pick("DEFAULT_MEMORY_MODE", "long_term"),
            database_path=Path(pick("DATABASE_PATH", "data/memory.db") or "data/memory.db"),
            short_term_max_turns=_parse_int("SHORT_TERM_MAX_TURNS", source.get("SHORT_TERM_MAX_TURNS"), "20"),
            long_term_max_facts=_parse_int("LONG_TERM_MAX_FACTS", source.get("LONG_TERM_MAX_FACTS"), "50"),
            max_fact_length=_parse_int("MAX_FACT_LENGTH", source.get("MAX_FACT_LENGTH"), "300"),
            max_new_facts_per_request=_parse_int(
                "MAX_NEW_FACTS_PER_REQUEST",
                source.get("MAX_NEW_FACTS_PER_REQUEST"),
                "5",
            ),
            max_context_chars=_parse_int("MAX_CONTEXT_CHARS", source.get("MAX_CONTEXT_CHARS"), "16000"),
            max_user_message_length=_parse_int(
                "MAX_USER_MESSAGE_LENGTH",
                source.get("MAX_USER_MESSAGE_LENGTH"),
                "4000",
            ),
            max_output_tokens=_parse_int("MAX_OUTPUT_TOKENS", source.get("MAX_OUTPUT_TOKENS"), "2000"),
            request_timeout=_parse_float("REQUEST_TIMEOUT", source.get("REQUEST_TIMEOUT"), "60"),
            log_level=pick("LOG_LEVEL", "INFO") or "INFO",
        )
    except ValidationError as exc:
        details = "; ".join(error["msg"].removeprefix("Value error, ") for error in exc.errors())
        raise ConfigError(f"Некорректная конфигурация: {details}") from exc
    except ConfigError:
        raise

    if require_tokens:
        if not settings.telegram_bot_token:
            raise ConfigError(
                "Не задан TELEGRAM_BOT_TOKEN. Укажите токен бота в файле .env и запустите приложение снова."
            )
        if not settings.openrouter_api_key:
            raise ConfigError(
                "Не задан OPENROUTER_API_KEY. Укажите ключ OpenRouter в файле .env и запустите приложение снова."
            )
    return settings


def configure_logging(level: str) -> None:
    """Настраивает журналы. Тексты сообщений и секреты сюда не пишутся кодом приложения."""

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("aiogram").setLevel(logging.INFO)
