"""SQLite-хранилище пользователей и долгосрочных фактов.

Соединение не передаётся между потоками: каждая операция открывает своё
соединение в рабочем потоке и закрывает его до возврата в event loop.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from services.exceptions import DatabaseError
from services.fact_processor import clean_fact, normalize_fact
from services.schemas import MemoryMode

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('stateless', 'short_term', 'long_term')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    fact TEXT NOT NULL,
    normalized_fact TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE,
    UNIQUE (user_id, normalized_fact)
);

CREATE INDEX IF NOT EXISTS idx_memory_facts_user_id
    ON memory_facts (user_id, id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Асинхронный фасад над синхронным sqlite3."""

    def __init__(
        self,
        path: Path | str,
        default_mode: MemoryMode = MemoryMode.LONG_TERM,
        *,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self.path = Path(path)
        self.default_mode = default_mode
        self.busy_timeout_ms = busy_timeout_ms

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=self.busy_timeout_ms / 1000)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
        try:
            connection.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            logger.warning("Не удалось включить WAL для SQLite")
        return connection

    async def _run(self, operation: str, func, *args):
        try:
            return await asyncio.to_thread(func, *args)
        except DatabaseError:
            raise
        except sqlite3.Error as exc:
            logger.error("Database error operation=%s error=%s", operation, type(exc).__name__)
            raise DatabaseError() from exc

    async def initialize(self) -> None:
        await self._run("initialize", self._initialize_sync)
        logger.info("База данных инициализирована path=%s", self.path)

    def _initialize_sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.executescript(SCHEMA)
            connection.commit()
        finally:
            connection.close()

    async def get_or_create_user(self, user_id: int) -> MemoryMode:
        return await self._run("get_or_create_user", self._get_or_create_user_sync, user_id)

    def _get_or_create_user_sync(self, user_id: int) -> MemoryMode:
        connection = self._connect()
        try:
            mode = self._ensure_user(connection, user_id)
            connection.commit()
            return mode
        finally:
            connection.close()

    def _ensure_user(self, connection: sqlite3.Connection, user_id: int) -> MemoryMode:
        row = connection.execute(
            "SELECT mode FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is not None:
            return MemoryMode(row["mode"])
        now = utc_now()
        connection.execute(
            "INSERT INTO users (user_id, mode, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, self.default_mode.value, now, now),
        )
        return self.default_mode

    async def get_user_mode(self, user_id: int) -> MemoryMode:
        return await self.get_or_create_user(user_id)

    async def set_user_mode(self, user_id: int, mode: MemoryMode) -> None:
        if not isinstance(mode, MemoryMode):
            raise ValueError("Режим памяти должен быть значением MemoryMode")
        await self._run("set_user_mode", self._set_user_mode_sync, user_id, mode)

    def _set_user_mode_sync(self, user_id: int, mode: MemoryMode) -> None:
        connection = self._connect()
        try:
            self._ensure_user(connection, user_id)
            now = utc_now()
            connection.execute(
                "UPDATE users SET mode = ?, updated_at = ? WHERE user_id = ?",
                (mode.value, now, user_id),
            )
            connection.commit()
        finally:
            connection.close()

    async def add_fact(self, user_id: int, fact: str) -> bool:
        saved, _duplicates = await self.add_facts(user_id, [fact])
        return saved == 1

    async def add_facts(self, user_id: int, facts: list[str]) -> tuple[int, int]:
        return await self._run("add_facts", self._add_facts_sync, user_id, list(facts))

    def _add_facts_sync(self, user_id: int, facts: list[str]) -> tuple[int, int]:
        connection = self._connect()
        saved = 0
        duplicates = 0
        try:
            self._ensure_user(connection, user_id)
            seen: set[str] = set()
            for fact in facts:
                cleaned = clean_fact(fact)
                if not cleaned:
                    continue
                normalized = normalize_fact(cleaned)
                if normalized in seen:
                    duplicates += 1
                    continue
                seen.add(normalized)
                now = utc_now()
                try:
                    connection.execute(
                        """
                        INSERT INTO memory_facts (
                            user_id, fact, normalized_fact, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (user_id, cleaned, normalized, now, now),
                    )
                    saved += 1
                except sqlite3.IntegrityError:
                    existing = connection.execute(
                        """
                        SELECT 1 FROM memory_facts
                        WHERE user_id = ? AND normalized_fact = ?
                        """,
                        (user_id, normalized),
                    ).fetchone()
                    if existing is None:
                        raise
                    duplicates += 1
            connection.commit()
            return saved, duplicates
        except sqlite3.Error:
            connection.rollback()
            raise
        finally:
            connection.close()

    async def get_facts(self, user_id: int, limit: int = 50, offset: int = 0) -> list[str]:
        return await self._run("get_facts", self._get_facts_sync, user_id, limit, offset)

    def _get_facts_sync(self, user_id: int, limit: int, offset: int) -> list[str]:
        safe_limit = max(0, int(limit))
        safe_offset = max(0, int(offset))
        if safe_limit == 0:
            return []
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT fact FROM memory_facts
                WHERE user_id = ?
                ORDER BY id ASC
                LIMIT ? OFFSET ?
                """,
                (user_id, safe_limit, safe_offset),
            ).fetchall()
            return [row["fact"] for row in rows]
        finally:
            connection.close()

    async def get_recent_facts(self, user_id: int, limit: int) -> list[str]:
        """Самые свежие факты в хронологическом порядке внутри выборки."""

        return await self._run("get_recent_facts", self._get_recent_facts_sync, user_id, limit)

    def _get_recent_facts_sync(self, user_id: int, limit: int) -> list[str]:
        safe_limit = max(0, int(limit))
        if safe_limit == 0:
            return []
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT fact FROM (
                    SELECT fact, id FROM memory_facts
                    WHERE user_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (user_id, safe_limit),
            ).fetchall()
            return [row["fact"] for row in rows]
        finally:
            connection.close()

    async def count_facts(self, user_id: int) -> int:
        return await self._run("count_facts", self._count_facts_sync, user_id)

    def _count_facts_sync(self, user_id: int) -> int:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM memory_facts WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            return int(row["total"])
        finally:
            connection.close()

    async def clear_facts(self, user_id: int) -> int:
        return await self._run("clear_facts", self._clear_facts_sync, user_id)

    def _clear_facts_sync(self, user_id: int) -> int:
        connection = self._connect()
        try:
            cursor = connection.execute(
                "DELETE FROM memory_facts WHERE user_id = ?",
                (user_id,),
            )
            connection.commit()
            return int(cursor.rowcount)
        except sqlite3.Error:
            connection.rollback()
            raise
        finally:
            connection.close()
