"""Сценарий одного пользовательского сообщения: память, промпт, модель."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime

from config import Settings
from services.exceptions import ContextLimitError, LLMError
from services.fact_processor import prepare_facts
from services.llm_client import LLMClient
from services.memory_manager import MemoryManager, RuntimeStats
from services.prompt_builder import build_messages
from services.schemas import MemoryMode
from storage.database import Database

logger = logging.getLogger(__name__)

STALE_MEMORY_NOTICE = (
    "Пока готовился ответ, память была очищена или режим изменён. "
    "Текст ниже подготовлен по прежнему состоянию и не сохранён. "
    "Текущая память его не учитывает."
)


@dataclass(frozen=True)
class StatsView:
    mode: MemoryMode
    primary_model: str
    fallback_model: str
    last_model: str | None
    free_only: bool
    short_turns: int
    short_limit: int
    fact_count: int
    fact_prompt_limit: int
    last_success_at: datetime | None
    last_context_chars: int | None


class DialogService:
    """Связывает память, промпт и LLM. Команды бота сюда не попадают."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        memory: MemoryManager,
        llm: LLMClient,
    ) -> None:
        self.settings = settings
        self.database = database
        self.memory = memory
        self.llm = llm

    async def handle_text(self, user_id: int, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return "Отправьте непустое текстовое сообщение."
        if len(cleaned) > self.settings.max_user_message_length:
            return (
                "Сообщение слишком длинное. "
                f"Максимум {self.settings.max_user_message_length} символов."
            )

        async with self.memory.processing(user_id):
            snapshot = await self.memory.capture(user_id)
            try:
                package = build_messages(
                    mode=snapshot.mode,
                    user_text=cleaned,
                    history=snapshot.history,
                    facts=snapshot.facts,
                    max_context_chars=self.settings.max_context_chars,
                    max_facts=self.settings.long_term_max_facts,
                    max_new_facts=self.settings.max_new_facts_per_request,
                    max_fact_length=self.settings.max_fact_length,
                )
            except ContextLimitError as exc:
                return exc.user_message

            logger.info(
                "Dialog request user_id=%s mode=%s history_turns=%s facts=%s context_chars=%s",
                user_id,
                snapshot.mode.value,
                package.history_turns,
                len(package.facts_included),
                package.context_chars,
            )
            started = time.perf_counter()
            try:
                result = await self.llm.generate(
                    package.messages,
                    structured=snapshot.mode is MemoryMode.LONG_TERM,
                )
            except LLMError as exc:
                logger.error("LLM error user_id=%s", user_id)
                return exc.user_message
            duration_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                "Dialog finished user_id=%s duration_ms=%s model=%s fallback=%s",
                user_id,
                duration_ms,
                result.model,
                result.used_fallback,
            )

            facts_to_save: list[str] | None = None
            if snapshot.mode is MemoryMode.LONG_TERM and result.theses_trusted:
                batch = prepare_facts(
                    result.theses,
                    max_count=self.settings.max_new_facts_per_request,
                    max_length=self.settings.max_fact_length,
                )
                logger.info(
                    "Fact filter user_id=%s accepted=%s duplicates=%s secrets=%s empty=%s too_long=%s",
                    user_id,
                    len(batch.accepted),
                    batch.skipped_duplicates,
                    batch.skipped_secrets,
                    batch.skipped_empty,
                    batch.skipped_too_long,
                )
                facts_to_save = batch.accepted
            elif snapshot.mode is MemoryMode.LONG_TERM:
                logger.info("Theses were not saved user_id=%s", user_id)

            saved = await self.memory.commit(
                user_id,
                snapshot,
                cleaned,
                result.message,
                facts_to_save,
                model=result.model,
                context_chars=package.context_chars,
            )
            if not saved:
                return f"{STALE_MEMORY_NOTICE}\n\n{result.message}"
            return result.message

    async def build_stats(self, user_id: int) -> StatsView:
        mode = await self.memory.get_mode(user_id)
        runtime: RuntimeStats = await self.memory.stats(user_id)
        return StatsView(
            mode=mode,
            primary_model=self.settings.openrouter_model,
            fallback_model=self.settings.openrouter_fallback_model,
            last_model=runtime.last_model,
            free_only=self.settings.free_only,
            short_turns=await self.memory.history_count(user_id),
            short_limit=self.settings.short_term_max_turns,
            fact_count=await self.database.count_facts(user_id),
            fact_prompt_limit=self.settings.long_term_max_facts,
            last_success_at=runtime.last_success_at,
            last_context_chars=runtime.last_context_chars,
        )
