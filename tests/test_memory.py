"""Тесты краткосрочной памяти и переключения режимов."""

from services.schemas import DialogueTurn, MemoryMode
from tests.conftest import build_stack


async def _commit(memory, user_id, question, answer, mode_snapshot=None):
    snapshot = mode_snapshot or await memory.capture(user_id)
    return await memory.commit(
        user_id,
        snapshot,
        question,
        answer,
        None,
        model="test-model",
        context_chars=100,
    )


async def test_add_get_and_order(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    assert await _commit(stack.memory, 1, "Первый", "Ответ 1") is True
    assert await _commit(stack.memory, 1, "Второй", "Ответ 2") is True
    history = await stack.memory.history(1)
    assert [(turn.user_text, turn.assistant_text) for turn in history] == [
        ("Первый", "Ответ 1"),
        ("Второй", "Ответ 2"),
    ]
    assert await stack.memory.history_count(1) == 2


async def test_eviction_keeps_latest_pairs(tmp_path):
    stack = await build_stack(tmp_path, settings_overrides={"short_term_max_turns": 2})
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    for index in range(3):
        await _commit(stack.memory, 1, f"q{index}", f"a{index}")
    history = await stack.memory.history(1)
    assert [turn.user_text for turn in history] == ["q1", "q2"]
    assert all(isinstance(turn, DialogueTurn) for turn in history)


async def test_clear_history(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    await _commit(stack.memory, 1, "вопрос", "ответ")
    await stack.memory.reset(1)
    assert await stack.memory.history(1) == []


async def test_users_are_isolated(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    await stack.memory.set_mode(2, MemoryMode.SHORT_TERM)
    await _commit(stack.memory, 1, "только первый", "да")
    await _commit(stack.memory, 2, "только второй", "да")
    assert [turn.user_text for turn in await stack.memory.history(1)] == ["только первый"]
    assert [turn.user_text for turn in await stack.memory.history(2)] == ["только второй"]


async def test_stateless_does_not_store_history_or_load_facts(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.database.add_fact(1, "Скрытый факт")
    await stack.memory.set_mode(1, MemoryMode.STATELESS)
    calls = {"facts": 0}
    original = stack.database.get_recent_facts

    async def wrapped(*args, **kwargs):
        calls["facts"] += 1
        return await original(*args, **kwargs)

    stack.database.get_recent_facts = wrapped
    snapshot = await stack.memory.capture(1)
    assert snapshot.mode is MemoryMode.STATELESS
    assert snapshot.history == []
    assert snapshot.facts == []
    assert calls["facts"] == 0
    await stack.memory.commit(
        1,
        snapshot,
        "Меня зовут Алексей",
        "Здравствуйте",
        ["нельзя сохранить"],
        model="m",
        context_chars=10,
    )
    assert await stack.memory.history(1) == []
    assert await stack.database.count_facts(1) == 1


async def test_short_term_does_not_load_facts(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.database.add_fact(1, "Факт в базе")
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    snapshot = await stack.memory.capture(1)
    assert snapshot.facts == []
    assert snapshot.history == []


async def test_mode_change_clears_history_same_mode_does_not(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    await _commit(stack.memory, 1, "сохранить", "ок")
    same = await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    assert same.changed is False
    assert await stack.memory.history_count(1) == 1
    changed = await stack.memory.set_mode(1, MemoryMode.LONG_TERM)
    assert changed.changed is True
    assert await stack.memory.history(1) == []
    assert await stack.database.count_facts(1) == 0


async def test_commit_after_reset_is_discarded(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.database.add_fact(1, "Старый факт")
    snapshot = await stack.memory.capture(1)
    await stack.memory.reset(1)
    saved = await stack.memory.commit(
        1,
        snapshot,
        "новый вопрос",
        "новый ответ",
        ["Новый факт"],
        model="m",
        context_chars=42,
    )
    assert saved is False
    assert await stack.memory.history(1) == []
    assert await stack.database.count_facts(1) == 0
    stats = await stack.memory.stats(1)
    assert stats.last_model is None
    assert stats.last_context_chars is None


async def test_long_term_capture_is_limited_to_user(tmp_path):
    stack = await build_stack(tmp_path)
    await stack.database.add_fact(1, "Свой факт")
    await stack.database.add_fact(2, "Чужой факт")
    snapshot = await stack.memory.capture(1)
    assert snapshot.facts == ["Свой факт"]
    assert "Чужой факт" not in snapshot.facts
