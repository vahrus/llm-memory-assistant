"""Краткосрочная память в RAM и координация с SQLite.

Архитектура однопроцессная. Для каждого пользователя, который написал боту,
хранится небольшой объект сессии: две блокировки, счётчик эпохи, deque
истории и статистика последнего запроса. Объекты живут до остановки
процесса. Это ограничение учебного проекта, а не многосерверная схема.

Порядок сообщений одного пользователя задаёт processing_lock.
Состояние памяти защищает state_lock. Сброс не ждёт окончания запроса к
модели: он увеличивает эпоху. Завершившийся запрос записывает факты и
историю только если эпоха не изменилась.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import AsyncIterator

from config import Settings
from services.schemas import DialogueTurn, MemoryMode
from storage.database import Database

logger = logging.getLogger(__name__)


@dataclass
class RuntimeStats:
    last_model: str | None = None
    last_success_at: datetime | None = None
    last_context_chars: int | None = None


@dataclass
class UserRuntime:
    processing_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    state_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    epoch: int = 0
    history: deque[DialogueTurn] = field(default_factory=deque)
    stats: RuntimeStats = field(default_factory=RuntimeStats)
    pending_reset_token: str | None = None


@dataclass(frozen=True)
class ModeSwitch:
    mode: MemoryMode
    changed: bool


@dataclass(frozen=True)
class TurnSnapshot:
    mode: MemoryMode
    epoch: int
    history: list[DialogueTurn]
    facts: list[str]


class MemoryManager:
    """Изолированная память пользователей в пределах одного процесса."""

    def __init__(self, settings: Settings, database: Database) -> None:
        self.settings = settings
        self.database = database
        self._users: dict[int, UserRuntime] = {}

    def _runtime(self, user_id: int) -> UserRuntime:
        runtime = self._users.get(user_id)
        if runtime is None:
            runtime = UserRuntime(
                history=deque(maxlen=self.settings.short_term_max_turns),
            )
            self._users[user_id] = runtime
        return runtime

    @asynccontextmanager
    async def processing(self, user_id: int) -> AsyncIterator[None]:
        runtime = self._runtime(user_id)
        async with runtime.processing_lock:
            yield

    @asynccontextmanager
    async def _state(self, user_id: int) -> AsyncIterator[UserRuntime]:
        runtime = self._runtime(user_id)
        async with runtime.state_lock:
            yield runtime

    async def get_mode(self, user_id: int) -> MemoryMode:
        async with self._state(user_id):
            return await self.database.get_user_mode(user_id)

    async def set_mode(self, user_id: int, mode: MemoryMode) -> ModeSwitch:
        async with self._state(user_id):
            current = await self.database.get_user_mode(user_id)
            if current is mode:
                logger.info("Memory mode unchanged user_id=%s mode=%s", user_id, mode.value)
                return ModeSwitch(mode=mode, changed=False)
            await self.database.set_user_mode(user_id, mode)
            runtime = self._runtime(user_id)
            runtime.epoch += 1
            runtime.history.clear()
            logger.info(
                "Memory mode changed user_id=%s from=%s to=%s",
                user_id,
                current.value,
                mode.value,
            )
            return ModeSwitch(mode=mode, changed=True)

    async def history(self, user_id: int) -> list[DialogueTurn]:
        async with self._state(user_id):
            return list(self._runtime(user_id).history)

    async def history_count(self, user_id: int) -> int:
        async with self._state(user_id):
            return len(self._runtime(user_id).history)

    async def capture(self, user_id: int) -> TurnSnapshot:
        async with self._state(user_id):
            mode = await self.database.get_user_mode(user_id)
            runtime = self._runtime(user_id)
            epoch = runtime.epoch
            if mode is MemoryMode.STATELESS:
                history: list[DialogueTurn] = []
                facts: list[str] = []
            elif mode is MemoryMode.SHORT_TERM:
                history = list(runtime.history)
                facts = []
            else:
                history = list(runtime.history)
                facts = await self.database.get_recent_facts(
                    user_id,
                    self.settings.long_term_max_facts,
                )
                logger.info("Loaded facts user_id=%s count=%s", user_id, len(facts))
            return TurnSnapshot(mode=mode, epoch=epoch, history=history, facts=facts)

    async def commit(
        self,
        user_id: int,
        snapshot: TurnSnapshot,
        user_text: str,
        assistant_text: str,
        facts: list[str] | None,
        *,
        model: str,
        context_chars: int,
    ) -> bool:
        async with self._state(user_id):
            runtime = self._runtime(user_id)
            if runtime.epoch != snapshot.epoch:
                logger.info("Commit skipped after memory change user_id=%s", user_id)
                return False
            if snapshot.mode is not MemoryMode.STATELESS:
                runtime.history.append(
                    DialogueTurn(user_text=user_text, assistant_text=assistant_text)
                )
            if snapshot.mode is MemoryMode.LONG_TERM and facts is not None:
                saved, duplicates = await self.database.add_facts(user_id, facts)
                logger.info(
                    "Saved facts user_id=%s saved=%s duplicates=%s",
                    user_id,
                    saved,
                    duplicates,
                )
            runtime.stats = RuntimeStats(
                last_model=model,
                last_success_at=datetime.now(timezone.utc),
                last_context_chars=context_chars,
            )
            return True

    async def reset(self, user_id: int) -> None:
        async with self._state(user_id):
            runtime = self._runtime(user_id)
            await self._apply_reset(runtime, user_id)
            runtime.pending_reset_token = None

    async def _apply_reset(self, runtime: UserRuntime, user_id: int) -> None:
        deleted = await self.database.clear_facts(user_id)
        runtime.epoch += 1
        runtime.history.clear()
        runtime.stats = RuntimeStats()
        logger.info("Memory cleared user_id=%s deleted_facts=%s", user_id, deleted)

    async def issue_reset_token(self, user_id: int) -> str:
        token = secrets.token_hex(4)
        async with self._state(user_id):
            await self.database.get_or_create_user(user_id)
            runtime = self._runtime(user_id)
            runtime.pending_reset_token = token
            return token

    async def confirm_reset(self, user_id: int, token: str) -> bool:
        async with self._state(user_id):
            runtime = self._runtime(user_id)
            if not token or runtime.pending_reset_token != token:
                return False
            await self._apply_reset(runtime, user_id)
            runtime.pending_reset_token = None
            return True

    async def cancel_reset(self, user_id: int, token: str) -> bool:
        async with self._state(user_id):
            runtime = self._runtime(user_id)
            if not token or runtime.pending_reset_token != token:
                return False
            runtime.pending_reset_token = None
            return True

    async def stats(self, user_id: int) -> RuntimeStats:
        async with self._state(user_id):
            runtime = self._runtime(user_id)
            current = runtime.stats
            return RuntimeStats(
                last_model=current.last_model,
                last_success_at=current.last_success_at,
                last_context_chars=current.last_context_chars,
            )
