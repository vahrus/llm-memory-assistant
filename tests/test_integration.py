"""Сквозные сценарии памяти на mock-клиенте OpenRouter."""

import asyncio
import json
import logging

import pytest

from services.assistant import STALE_MEMORY_NOTICE
from services.llm_client import LLMClient, MSG_FORMAT
from services.memory_manager import MemoryManager
from services.schemas import MemoryMode
from storage.database import Database
from tests.conftest import PRIMARY, build_stack, make_response


def _scripted(calls: list, *, facts_from_text: bool = True):
    async def create(**kwargs):
        calls.append(kwargs)
        last = kwargs["messages"][-1]["content"]
        if "response_format" in kwargs:
            thesis = f"Пользователь сообщил: {last}" if facts_from_text else "Пользователь изучает Python"
            body = json.dumps(
                {"theses": [thesis], "message": "Запомнил важное."},
                ensure_ascii=False,
            )
        else:
            body = f"Ответ на: {last}"
        return make_response(body, kwargs["model"])

    return create


def _roles(call: dict) -> list[str]:
    return [item["role"] for item in call["messages"]]


def _joined(call: dict) -> str:
    return "\n".join(item["content"] for item in call["messages"])


async def test_stateless_cycle_and_exact_messages(tmp_path):
    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls))
    await stack.memory.set_mode(1, MemoryMode.STATELESS)
    first = await stack.assistant.handle_text(1, "Меня зовут Алексей. Я изучаю Python")
    second = await stack.assistant.handle_text(1, "Как меня зовут и что я изучаю?")
    assert "Алексей" not in second
    assert _roles(calls[0]) == ["system", "user"]
    assert calls[0]["messages"][-1]["content"] == "Меня зовут Алексей. Я изучаю Python"
    assert _roles(calls[1]) == ["system", "user"]
    assert calls[1]["messages"][-1]["content"] == "Как меня зовут и что я изучаю?"
    assert "Алексей" not in _joined(calls[1])
    assert "response_format" not in calls[0]
    assert await stack.memory.history_count(1) == 0
    assert await stack.database.count_facts(1) == 0
    assert "Ответ на:" in first


async def test_short_term_cycle_uses_previous_turn(tmp_path):
    calls: list = []
    stack = await build_stack(tmp_path, create=_answer_sequence(calls, ["42", "126"]))
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    await stack.assistant.handle_text(1, "Сколько будет 17 + 25?")
    await stack.assistant.handle_text(1, "А теперь умножь результат на 3")
    second = calls[1]
    assert _roles(second) == ["system", "user", "assistant", "user"]
    assert second["messages"][1]["content"] == "Сколько будет 17 + 25?"
    assert second["messages"][2]["content"] == "42"
    assert second["messages"][3]["content"] == "А теперь умножь результат на 3"
    assert "СОХРАНЁННЫЕ ФАКТЫ" not in _joined(second)
    assert "response_format" not in second
    assert await stack.database.count_facts(1) == 0
    assert await stack.memory.history_count(1) == 2


def _answer_sequence(calls: list, answers: list[str]):
    remaining = list(answers)

    async def create(**kwargs):
        calls.append(kwargs)
        text = remaining.pop(0) if remaining else "нет ответа"
        return make_response(text, kwargs["model"])

    return create


async def test_long_term_cycle_saves_fact_and_puts_it_into_next_prompt(tmp_path):
    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls, facts_from_text=False))
    reply = await stack.assistant.handle_text(
        1,
        "Я изучаю Python, разрабатываю Telegram-ботов и предпочитаю короткие ответы",
    )
    assert reply == "Запомнил важное."
    assert "{" not in reply
    facts = await stack.database.get_facts(1, limit=10, offset=0)
    assert facts == ["Пользователь изучает Python"]
    await stack.assistant.handle_text(1, "Какие технологии я изучаю?")
    system = calls[1]["messages"][0]["content"]
    assert "Пользователь изучает Python" in system
    assert "недоверенные" in system
    assert calls[1]["messages"][1] == {
        "role": "user",
        "content": "Я изучаю Python, разрабатываю Telegram-ботов и предпочитаю короткие ответы",
    }
    assert calls[1]["messages"][2]["role"] == "assistant"
    assert calls[1]["messages"][-1]["content"] == "Какие технологии я изучаю?"
    assert calls[1]["temperature"] == calls[0]["temperature"]
    assert calls[1]["max_tokens"] == calls[0]["max_tokens"]
    assert "response_format" in calls[0]
    assert calls[0]["model"] == PRIMARY


async def test_facts_and_mode_restored_but_short_history_is_not(tmp_path):
    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls, facts_from_text=False))
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    await stack.assistant.handle_text(1, "Краткий вопрос")
    await stack.memory.set_mode(1, MemoryMode.LONG_TERM)
    await stack.assistant.handle_text(1, "Я изучаю Python")
    assert await stack.memory.history_count(1) == 1

    restarted_db = Database(stack.database.path, default_mode=MemoryMode.STATELESS)
    await restarted_db.initialize()
    restarted_memory = MemoryManager(stack.settings, restarted_db)
    assert await restarted_memory.get_mode(1) is MemoryMode.LONG_TERM
    assert await restarted_memory.history(1) == []
    assert await restarted_db.get_facts(1, limit=10, offset=0) == ["Пользователь изучает Python"]

    from services.assistant import DialogService

    assistant = DialogService(stack.settings, restarted_db, restarted_memory, stack.llm)
    calls.clear()
    await assistant.handle_text(1, "Какие технологии я изучаю?")
    system = calls[0]["messages"][0]["content"]
    assert "Пользователь изучает Python" in system
    assert _roles(calls[0]) == ["system", "user"]


async def test_reset_survives_new_instance(tmp_path):
    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls, facts_from_text=False))
    await stack.assistant.handle_text(1, "Я изучаю Python")
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    await stack.memory.reset(1)
    assert await stack.database.count_facts(1) == 0
    assert await stack.memory.history(1) == []
    assert await stack.memory.get_mode(1) is MemoryMode.SHORT_TERM

    restarted = Database(stack.database.path)
    await restarted.initialize()
    assert await restarted.count_facts(1) == 0
    assert await restarted.get_user_mode(1) is MemoryMode.SHORT_TERM


async def test_two_users_are_isolated(tmp_path):
    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls))
    await stack.assistant.handle_text(1, "Я изучаю Python")
    await stack.assistant.handle_text(2, "Я изучаю Go")
    calls.clear()
    await stack.assistant.handle_text(2, "Что я изучаю?")
    system = calls[0]["messages"][0]["content"]
    assert "Я изучаю Go" in system
    assert "Я изучаю Python" not in system
    assert [turn.user_text for turn in await stack.memory.history(1)] == ["Я изучаю Python"]
    assert await stack.database.get_facts(1, limit=10, offset=0) != await stack.database.get_facts(
        2, limit=10, offset=0
    )


async def test_mode_switching_hides_and_restores_facts(tmp_path):
    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls, facts_from_text=False))
    await stack.assistant.handle_text(1, "Я изучаю Python")
    await stack.memory.set_mode(1, MemoryMode.STATELESS)
    assert await stack.memory.history(1) == []
    calls.clear()
    await stack.assistant.handle_text(1, "Что ты знаешь обо мне?")
    assert "Пользователь изучает Python" not in _joined(calls[0])
    assert _roles(calls[0]) == ["system", "user"]
    assert await stack.database.count_facts(1) == 1

    same = await stack.memory.set_mode(1, MemoryMode.STATELESS)
    assert same.changed is False
    await stack.memory.set_mode(1, MemoryMode.LONG_TERM)
    calls.clear()
    await stack.assistant.handle_text(1, "Какие технологии я изучаю?")
    assert "Пользователь изучает Python" in calls[0]["messages"][0]["content"]
    assert _roles(calls[0]) == ["system", "user"]


async def test_invalid_theses_keep_message_without_new_facts(tmp_path):
    async def create(**kwargs):
        return make_response('{"message": "Текст есть", "theses": "не список"}', kwargs["model"])

    stack = await build_stack(tmp_path, create=create)
    reply = await stack.assistant.handle_text(1, "Привет")
    assert reply == "Текст есть"
    assert await stack.database.count_facts(1) == 0
    assert await stack.memory.history_count(1) == 1


async def test_invalid_structured_response_does_not_save_facts(tmp_path):
    calls: list = []

    async def create(**kwargs):
        calls.append(kwargs)
        return make_response("это не json", kwargs["model"])

    stack = await build_stack(tmp_path, create=create)
    reply = await stack.assistant.handle_text(1, "Меня зовут Алексей")
    assert reply == MSG_FORMAT
    assert await stack.database.count_facts(1) == 0
    assert await stack.memory.history(1) == []
    assert len(calls) == 2


async def test_reset_during_inflight_request_discards_late_save(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list = []

    async def create(**kwargs):
        calls.append(kwargs)
        started.set()
        await release.wait()
        return make_response(
            json.dumps(
                {"theses": ["Пользователь любит чай"], "message": "Чай учтён."},
                ensure_ascii=False,
            ),
            kwargs["model"],
        )

    stack = await build_stack(tmp_path, create=create)
    task = asyncio.create_task(stack.assistant.handle_text(1, "Я люблю чай"))
    await asyncio.wait_for(started.wait(), timeout=2)
    await stack.memory.reset(1)
    release.set()
    reply = await task
    assert STALE_MEMORY_NOTICE in reply
    assert "Чай учтён." in reply
    assert await stack.database.count_facts(1) == 0
    assert await stack.memory.history(1) == []
    stats = await stack.memory.stats(1)
    assert stats.last_model is None
    assert len(calls) == 1


async def test_mode_switch_during_inflight_request_discards_late_save(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def create(**kwargs):
        started.set()
        await release.wait()
        return make_response(
            json.dumps(
                {"theses": ["Новый факт"], "message": "Запомнил новый факт."},
                ensure_ascii=False,
            ),
            kwargs["model"],
        )

    stack = await build_stack(tmp_path, create=create)
    await stack.database.add_fact(1, "Старый факт")
    task = asyncio.create_task(stack.assistant.handle_text(1, "Запомни новое"))
    await asyncio.wait_for(started.wait(), timeout=2)
    await stack.memory.set_mode(1, MemoryMode.STATELESS)
    release.set()
    reply = await task
    assert STALE_MEMORY_NOTICE in reply
    assert "Запомнил новый факт." in reply
    assert await stack.database.get_facts(1) == ["Старый факт"]
    assert await stack.memory.history(1) == []
    stats = await stack.memory.stats(1)
    assert stats.last_model is None


async def test_truncated_long_term_answer_does_not_save_facts(tmp_path):
    async def create(**kwargs):
        return make_response(
            json.dumps(
                {"theses": ["Пользователь любит чай"], "message": "Чай."},
                ensure_ascii=False,
            ),
            kwargs["model"],
            finish_reason="length",
        )

    stack = await build_stack(tmp_path, create=create)
    reply = await stack.assistant.handle_text(1, "Я люблю чай")
    assert "Чай." in reply
    assert "обрезан" in reply
    assert await stack.database.count_facts(1) == 0
    assert await stack.memory.history_count(1) == 1


async def test_messages_of_one_user_are_ordered_and_users_run_in_parallel(tmp_path):
    order: list[str] = []
    first_started = asyncio.Event()
    second_inside = asyncio.Event()
    release_first = asyncio.Event()
    entered: list[str] = []
    both = asyncio.Event()
    release_all = asyncio.Event()

    async def create(**kwargs):
        text = kwargs["messages"][-1]["content"]
        if text in {"u1", "u2"}:
            entered.append(text)
            if len(entered) == 2:
                both.set()
            await release_all.wait()
            return make_response("ok " + text, kwargs["model"])
        order.append("start:" + text)
        if text == "второй":
            second_inside.set()
        if text == "первый":
            first_started.set()
            await release_first.wait()
        order.append("end:" + text)
        return make_response("ok " + text, kwargs["model"])

    stack = await build_stack(tmp_path, create=create)
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    await stack.memory.set_mode(2, MemoryMode.SHORT_TERM)
    await stack.memory.set_mode(3, MemoryMode.SHORT_TERM)

    first = asyncio.create_task(stack.assistant.handle_text(1, "первый"))
    await asyncio.wait_for(first_started.wait(), timeout=2)
    second = asyncio.create_task(stack.assistant.handle_text(1, "второй"))
    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
        await asyncio.wait_for(second_inside.wait(), timeout=0.2)
    assert order == ["start:первый"]
    release_first.set()
    await first
    await second
    assert order == ["start:первый", "end:первый", "start:второй", "end:второй"]

    user_two = asyncio.create_task(stack.assistant.handle_text(2, "u1"))
    user_three = asyncio.create_task(stack.assistant.handle_text(3, "u2"))
    await asyncio.wait_for(both.wait(), timeout=2)
    release_all.set()
    assert await user_two == "ok u1"
    assert await user_three == "ok u2"


async def test_dialog_does_not_log_message_text_or_facts(tmp_path, caplog):
    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls, facts_from_text=False))
    caplog.set_level(logging.DEBUG)
    await stack.assistant.handle_text(1, "УНИКАЛЬНАЯ-РЕПЛИКА-xyz")
    assert "УНИКАЛЬНАЯ-РЕПЛИКА-xyz" not in caplog.text
    assert "Пользователь изучает Python" not in caplog.text
    assert "test-openrouter-key" not in caplog.text


async def test_context_limit_does_not_call_model(tmp_path):
    calls: list = []
    stack = await build_stack(
        tmp_path,
        create=_scripted(calls),
        settings_overrides={"max_context_chars": 30},
    )
    reply = await stack.assistant.handle_text(1, "Сообщение не поместится")
    assert "контекст" in reply.lower()
    assert calls == []


async def test_new_llm_client_receives_same_messages_after_restart(tmp_path):
    """Отдельная проверка массива messages на границе mock-клиента после восстановления фактов."""

    calls: list = []
    stack = await build_stack(tmp_path, create=_scripted(calls, facts_from_text=False))
    await stack.assistant.handle_text(1, "Я изучаю Python")
    database = Database(stack.database.path)
    await database.initialize()
    memory = MemoryManager(stack.settings, database)
    raw_calls: list = []

    async def create(**kwargs):
        raw_calls.append(kwargs)
        return make_response(
            json.dumps({"theses": [], "message": "Помню Python."}, ensure_ascii=False),
            kwargs["model"],
        )

    from tests.conftest import default_catalog

    async def fetch():
        return default_catalog()

    llm = LLMClient(stack.settings, client=_client(create), catalog_fetcher=fetch)
    from services.assistant import DialogService

    assistant = DialogService(stack.settings, database, memory, llm)
    reply = await assistant.handle_text(1, "Что я изучаю?")
    assert reply == "Помню Python."
    messages = raw_calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert "Пользователь изучает Python" in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": "Что я изучаю?"}
    assert all(item["role"] in {"system", "user", "assistant"} for item in messages)
    assert [item["content"] for item in messages].count("Что я изучаю?") == 1


def _client(create):
    from unittest.mock import AsyncMock

    raw = AsyncMock()
    raw.chat.completions.create = create
    return raw
