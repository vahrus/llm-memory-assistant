"""Тесты SQLite."""

import sqlite3

import pytest

from services.exceptions import DatabaseError
from services.schemas import MemoryMode
from storage.database import Database


async def test_schema_and_reinitialize(database):
    connection = database._connect()
    try:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(journal).lower() == "wal"
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        indexes = {
            row[1]
            for row in connection.execute("PRAGMA index_list(memory_facts)").fetchall()
        }
    finally:
        connection.close()
    assert {"users", "memory_facts"} <= tables
    assert "idx_memory_facts_user_id" in indexes
    await database.add_fact(1, "Факт до повторной инициализации")
    await database.initialize()
    assert await database.get_facts(1, limit=10, offset=0) == ["Факт до повторной инициализации"]


async def test_user_mode_roundtrip(database):
    assert await database.get_or_create_user(5) is MemoryMode.LONG_TERM
    await database.set_user_mode(5, MemoryMode.STATELESS)
    assert await database.get_user_mode(5) is MemoryMode.STATELESS
    with pytest.raises(ValueError):
        await database.set_user_mode(5, "nope")


async def test_mode_check_constraint(database):
    connection = sqlite3.connect(database.path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO users (user_id, mode, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (99, "invalid", "t", "t"),
            )
    finally:
        connection.close()


async def test_facts_pagination_duplicates_and_isolation(database):
    assert await database.add_fact(1, "  Первый   факт  ") is True
    saved_empty, _duplicates = await database.add_facts(1, ["   "])
    assert saved_empty == 0
    assert await database.get_recent_facts(1, limit=0) == []
    assert await database.get_facts(1, limit=10, offset=0) == ["Первый факт"]
    assert await database.add_fact(1, "первый факт") is False
    saved, duplicates = await database.add_facts(
        1,
        ["Второй факт", "второй факт", "Третий факт"],
    )
    assert saved == 2
    assert duplicates == 1
    assert await database.count_facts(1) == 3
    assert await database.get_facts(1, limit=1, offset=1) == ["Второй факт"]
    assert await database.get_recent_facts(1, limit=2) == ["Второй факт", "Третий факт"]
    assert await database.get_facts(1, limit=0, offset=0) == []

    await database.add_fact(2, "Факт второго")
    assert await database.get_facts(1, limit=10, offset=0) == [
        "Первый факт",
        "Второй факт",
        "Третий факт",
    ]
    assert await database.clear_facts(1) == 3
    assert await database.count_facts(1) == 0
    assert await database.count_facts(2) == 1


async def test_special_characters_and_sql_injection(database):
    payload = "'); DROP TABLE memory_facts;--"
    special = 'Цитата "да" и эмодзи 🐍 и символ \''
    assert await database.add_fact(3, payload) is True
    assert await database.add_fact(3, special) is True
    assert await database.get_facts(3, limit=10, offset=0) == [payload, special]
    connection = sqlite3.connect(database.path)
    try:
        names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    finally:
        connection.close()
    assert "memory_facts" in names
    assert "users" in names


async def test_foreign_key_cascade(database):
    await database.add_fact(4, "Удалится вместе с пользователем")
    connection = sqlite3.connect(database.path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("DELETE FROM users WHERE user_id = ?", (4,))
        connection.commit()
    finally:
        connection.close()
    assert await database.count_facts(4) == 0


async def test_facts_and_mode_survive_reopen(tmp_path):
    path = tmp_path / "nested" / "memory.db"
    first = Database(path, default_mode=MemoryMode.LONG_TERM)
    await first.initialize()
    await first.set_user_mode(8, MemoryMode.SHORT_TERM)
    await first.add_fact(8, "Факт после закрытия")
    second = Database(path, default_mode=MemoryMode.STATELESS)
    await second.initialize()
    assert await second.get_user_mode(8) is MemoryMode.SHORT_TERM
    assert await second.get_facts(8, limit=10, offset=0) == ["Факт после закрытия"]


async def test_database_error_is_mapped(database, monkeypatch):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk")

    monkeypatch.setattr(sqlite3, "connect", broken)
    with pytest.raises(DatabaseError, match="базой данных"):
        await database.count_facts(1)


async def test_timestamps_are_utc(database):
    await database.get_or_create_user(6)
    connection = database._connect()
    try:
        row = connection.execute(
            "SELECT created_at, updated_at FROM users WHERE user_id = ?",
            (6,),
        ).fetchone()
    finally:
        connection.close()
    assert "+00:00" in row["created_at"]
    assert "+00:00" in row["updated_at"]
