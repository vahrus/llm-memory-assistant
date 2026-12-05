"""Общие фикстуры. Тесты не ходят в сеть и не читают рабочий .env."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.handlers import AppContext
from config import Settings
from services.assistant import DialogService
from services.llm_client import LLMClient, ModelInfo
from services.memory_manager import MemoryManager
from services.schemas import MemoryMode
from storage.database import Database

PRIMARY = "nvidia/nemotron-3.5-super-vl:free"
FALLBACK = "nvidia/nemotron-3-ultra-550b-a55b:free"


def make_settings(database_path, **overrides) -> Settings:
    values = dict(
        telegram_bot_token="test-telegram-token",
        openrouter_api_key="test-openrouter-key",
        openrouter_base_url="https://openrouter.ai/api/v1",
        openrouter_model=PRIMARY,
        openrouter_fallback_model=FALLBACK,
        free_only=True,
        default_memory_mode=MemoryMode.LONG_TERM,
        database_path=database_path,
        short_term_max_turns=20,
        long_term_max_facts=50,
        max_fact_length=300,
        max_new_facts_per_request=5,
        max_context_chars=16000,
        max_user_message_length=4000,
        max_output_tokens=2000,
        request_timeout=60,
        log_level="INFO",
    )
    values.update(overrides)
    return Settings(**values)


def default_catalog() -> dict[str, ModelInfo]:
    return {
        PRIMARY: ModelInfo(
            model_id=PRIMARY,
            pricing_known=True,
            is_free=True,
            supports_structured=True,
        ),
        FALLBACK: ModelInfo(
            model_id=FALLBACK,
            pricing_known=True,
            is_free=True,
            supports_structured=False,
        ),
    }


def make_response(
    content: str,
    model: str = PRIMARY,
    finish_reason: str = "stop",
    refusal: str | None = None,
):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model=model)


@pytest.fixture
async def database(tmp_path):
    db = Database(tmp_path / "memory.db", default_mode=MemoryMode.LONG_TERM)
    await db.initialize()
    return db


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path / "memory.db")


async def build_stack(tmp_path, *, create=None, catalog=None, settings_overrides=None):
    settings = make_settings(tmp_path / "memory.db", **(settings_overrides or {}))
    database = Database(settings.database_path, default_mode=settings.default_memory_mode)
    await database.initialize()
    memory = MemoryManager(settings, database)
    raw_client = AsyncMock()
    raw_client.chat.completions.create = create or AsyncMock(return_value=make_response("Ответ"))

    async def fetch():
        return catalog or default_catalog()

    llm = LLMClient(settings, client=raw_client, catalog_fetcher=fetch)
    assistant = DialogService(settings, database, memory, llm)
    app = AppContext(database=database, memory=memory, assistant=assistant)
    return SimpleNamespace(
        settings=settings,
        database=database,
        memory=memory,
        llm=llm,
        client=raw_client,
        assistant=assistant,
        app=app,
    )
