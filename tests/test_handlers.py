"""Тесты обработчиков Telegram без сети и без реального бота."""

from unittest.mock import AsyncMock

from bot.commands import BOT_COMMANDS, register_commands
from bot.handlers import (
    cmd_help,
    cmd_history,
    cmd_long,
    cmd_mode,
    cmd_mytheses,
    cmd_reset,
    cmd_short,
    cmd_start,
    cmd_stateless,
    cmd_stats,
    format_history,
    on_menu_button,
    on_non_text,
    on_reset_callback,
    on_text,
    router,
    split_for_telegram,
    unknown_command,
)
from bot.keyboards import (
    BTN_FACTS,
    BTN_HELP,
    BTN_HISTORY,
    BTN_LONG,
    BTN_RESET,
    BTN_SHORT,
    BTN_STATELESS,
    BTN_STATS,
)
from services.exceptions import DatabaseError
from services.schemas import DialogueTurn, MemoryMode
from tests.conftest import PRIMARY, build_stack, make_response


class FakeUser:
    def __init__(self, user_id: int = 1) -> None:
        self.id = user_id


class FakeChat:
    def __init__(self, chat_type: str = "private", chat_id: int = 1) -> None:
        self.type = chat_type
        self.id = chat_id


class FakeMessage:
    def __init__(self, text: str = "", user_id: int = 1, chat_type: str = "private") -> None:
        self.text = text
        self.from_user = FakeUser(user_id)
        self.chat = FakeChat(chat_type, user_id)
        self.answers: list[dict] = []

    async def answer(self, text, **kwargs):
        self.answers.append({"text": text, **kwargs})
        return self


class FakeCallback:
    def __init__(self, data: str, user_id: int = 1, chat_type: str = "private") -> None:
        self.data = data
        self.from_user = FakeUser(user_id)
        self.message = FakeMessage(user_id=user_id, chat_type=chat_type)
        self.alerts: list[dict] = []

    async def answer(self, text: str = "", show_alert: bool = False):
        self.alerts.append({"text": text, "show_alert": show_alert})


def _texts(message: FakeMessage) -> str:
    return "\n".join(item["text"] for item in message.answers)


def _json_reply(message: str = "Готово", theses: list[str] | None = None) -> str:
    import json

    return json.dumps(
        {"theses": theses or [], "message": message},
        ensure_ascii=False,
    )


async def _stack(tmp_path, **kwargs):
    return await build_stack(tmp_path, **kwargs)


def test_router_handles_commands_before_free_text():
    names = [handler.callback.__name__ for handler in router.message.handlers]
    assert names.index("cmd_start") < names.index("on_menu_button")
    assert names.index("on_menu_button") < names.index("unknown_command")
    assert names.index("unknown_command") < names.index("on_text")
    assert names.index("on_text") < names.index("on_non_text")
    commands = [item.command for item in BOT_COMMANDS]
    assert commands == [
        "start",
        "stateless",
        "short",
        "long",
        "mode",
        "history",
        "mytheses",
        "stats",
        "reset",
        "help",
    ]


async def test_register_commands():
    bot = AsyncMock()
    await register_commands(bot)
    bot.set_my_commands.assert_awaited_once()


def test_split_long_text():
    parts = split_for_telegram("а" * 4500, limit=4000)
    assert len(parts) == 2
    assert all(len(part) <= 4000 for part in parts)
    assert "".join(parts) == "а" * 4500
    assert format_history([]) == "История диалога пока пуста"
    rendered = format_history([DialogueTurn("вопрос", "ответ")])
    assert "1. Пользователь: вопрос" in rendered
    assert "Ассистент: ответ" in rendered


async def test_start_help_and_mode(tmp_path):
    stack = await _stack(tmp_path)
    message = FakeMessage("/start")
    await cmd_start(message, stack.app)
    text = _texts(message)
    assert "Добро пожаловать в Memory AI" in text
    assert "Долгосрочная память" in text
    assert "OpenRouter" in text
    assert "reply_markup" in message.answers[-1]

    help_message = FakeMessage("/help")
    await cmd_help(help_message, stack.app)
    assert "/reset" in _texts(help_message)
    assert "учебный проект" in _texts(help_message)

    mode_message = FakeMessage("/mode")
    await cmd_mode(mode_message, stack.app)
    assert "Текущий режим" in _texts(mode_message)
    stack.client.chat.completions.create.assert_not_awaited()


async def test_mode_commands_and_buttons_do_not_call_llm(tmp_path):
    stack = await _stack(tmp_path)
    await cmd_stateless(FakeMessage("/stateless"), stack.app)
    await cmd_short(FakeMessage("/short"), stack.app)
    await cmd_long(FakeMessage("/long"), stack.app)
    assert await stack.memory.get_mode(1) is MemoryMode.LONG_TERM

    for text, expected in (
        (BTN_STATELESS, MemoryMode.STATELESS),
        (BTN_SHORT, MemoryMode.SHORT_TERM),
        (BTN_LONG, MemoryMode.LONG_TERM),
    ):
        message = FakeMessage(text)
        await on_menu_button(message, stack.app)
        assert await stack.memory.get_mode(1) is expected
        assert "включён" in _texts(message) or "уже включён" in _texts(message)

    same = FakeMessage(BTN_LONG)
    await on_menu_button(same, stack.app)
    assert "уже включён" in _texts(same)
    assert "не очищена" in _texts(same)
    stack.client.chat.completions.create.assert_not_awaited()


async def test_history_facts_stats_and_menu_buttons(tmp_path):
    stack = await _stack(tmp_path)
    await stack.database.add_fact(1, "Пользователь изучает Python")
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    snapshot = await stack.memory.capture(1)
    await stack.memory.commit(
        1,
        snapshot,
        "Меня зовут Алексей",
        "Приятно познакомиться",
        None,
        model=PRIMARY,
        context_chars=321,
    )

    history = FakeMessage("/history")
    await cmd_history(history, stack.app)
    assert "Меня зовут Алексей" in _texts(history)
    assert "Приятно познакомиться" in _texts(history)

    facts = FakeMessage("/mytheses")
    await cmd_mytheses(facts, stack.app)
    assert "Пользователь изучает Python" in _texts(facts)
    assert "не используются" in _texts(facts)

    empty_history = FakeMessage("/history", user_id=2)
    await cmd_history(empty_history, stack.app)
    assert "История диалога пока пуста" in _texts(empty_history)

    await stack.memory.set_mode(2, MemoryMode.STATELESS)
    no_facts = FakeMessage("/mytheses", user_id=2)
    await cmd_mytheses(no_facts, stack.app)
    assert "Долгосрочная память пока пуста" in _texts(no_facts)
    assert "не используются" in _texts(no_facts)

    stats = FakeMessage("/stats")
    await cmd_stats(stats, stack.app)
    rendered = _texts(stats)
    assert PRIMARY in rendered
    assert "включён" in rendered
    assert "321 символов" in rendered
    assert "Пар в краткосрочной памяти: 1" in rendered

    for button in (BTN_HISTORY, BTN_FACTS, BTN_STATS, BTN_HELP):
        message = FakeMessage(button)
        await on_menu_button(message, stack.app)
        assert message.answers
    stack.client.chat.completions.create.assert_not_awaited()


async def test_fact_pagination(tmp_path):
    stack = await _stack(tmp_path)
    for index in range(12):
        await stack.database.add_fact(1, f"Факт номер {index}")
    message = FakeMessage("/mytheses 2")
    await cmd_mytheses(message, stack.app)
    text = _texts(message)
    assert "Факт номер 10" in text
    assert "Факт номер 11" in text
    assert "Факт номер 0" not in text
    assert "Страница 2" in text
    assert "Всего сохранено фактов: 12" in text


async def test_unknown_command_and_buttons_are_not_sent_to_llm(tmp_path):
    stack = await _stack(tmp_path)
    unknown = FakeMessage("/unknown")
    await unknown_command(unknown, stack.app)
    assert "Неизвестная команда" in _texts(unknown)

    direct = FakeMessage("/stateless")
    await on_text(direct, stack.app)
    assert "Неизвестная команда" in _texts(direct)
    stack.client.chat.completions.create.assert_not_awaited()


async def test_non_text_message_is_not_sent_to_llm(tmp_path):
    stack = await _stack(tmp_path)
    message = FakeMessage("")
    message.text = None
    await on_non_text(message, stack.app)
    assert "только текстовые" in _texts(message)
    stack.client.chat.completions.create.assert_not_awaited()

    group = FakeMessage("", chat_type="group")
    group.text = None
    await on_non_text(group, stack.app)
    assert "личных сообщениях" in _texts(group)
    stack.client.chat.completions.create.assert_not_awaited()


async def test_dialog_too_long_message_and_split_reply(tmp_path):
    stack = await _stack(tmp_path)
    too_long = FakeMessage("а" * 4001)
    await on_text(too_long, stack.app)
    assert "слишком длинное" in _texts(too_long)
    stack.client.chat.completions.create.assert_not_awaited()

    blank = FakeMessage("   ")
    await on_text(blank, stack.app)
    assert "непустое" in _texts(blank)

    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    stack.client.chat.completions.create = AsyncMock(return_value=make_response("б" * 4500))
    long_reply = FakeMessage("Короткий вопрос")
    await on_text(long_reply, stack.app)
    assert len(long_reply.answers) == 2
    assert all(len(item["text"]) <= 4000 for item in long_reply.answers)
    assert stack.client.chat.completions.create.await_count == 1


async def test_group_chat_is_rejected(tmp_path):
    stack = await _stack(tmp_path)
    message = FakeMessage("Привет", chat_type="group")
    await on_text(message, stack.app)
    await cmd_start(FakeMessage("/start", chat_type="supergroup"), stack.app)
    assert "личных сообщениях" in _texts(message)
    stack.client.chat.completions.create.assert_not_awaited()

    callback = FakeCallback("rst:y:1:abcd", chat_type="group")
    await on_reset_callback(callback, stack.app)
    assert callback.alerts[0]["show_alert"] is True


async def test_api_error_is_reported_in_russian(tmp_path):
    stack = await _stack(tmp_path)

    class StatusError(Exception):
        def __init__(self) -> None:
            super().__init__("unauthorized")
            self.status_code = 401

    stack.client.chat.completions.create = AsyncMock(side_effect=StatusError())
    message = FakeMessage("Привет")
    await on_text(message, stack.app)
    assert "авторизоваться" in _texts(message)
    assert "Traceback" not in _texts(message)
    assert "test-openrouter-key" not in _texts(message)
    assert stack.client.chat.completions.create.await_count == 1


async def test_reset_confirm_cancel_stale_and_foreign_callback(tmp_path):
    stack = await _stack(tmp_path)
    await stack.database.add_fact(1, "Факт, который удалится")
    await stack.memory.set_mode(1, MemoryMode.SHORT_TERM)
    snapshot = await stack.memory.capture(1)
    await stack.memory.commit(
        1,
        snapshot,
        "вопрос",
        "ответ",
        None,
        model=PRIMARY,
        context_chars=10,
    )

    request = FakeMessage("/reset")
    await cmd_reset(request, stack.app)
    assert "нельзя отменить" in _texts(request)
    markup = request.answers[-1]["reply_markup"]
    confirm_data = markup.inline_keyboard[0][0].callback_data
    cancel_data = markup.inline_keyboard[0][1].callback_data

    foreign = FakeCallback(confirm_data, user_id=2)
    await on_reset_callback(foreign, stack.app)
    assert "другому пользователю" in foreign.alerts[-1]["text"]
    assert await stack.database.count_facts(1) == 1

    cancelled = FakeCallback(cancel_data, user_id=1)
    await on_reset_callback(cancelled, stack.app)
    assert "отменена" in _texts(cancelled.message).lower()
    assert await stack.database.count_facts(1) == 1
    assert await stack.memory.history_count(1) == 1

    stale_cancel = FakeCallback(cancel_data, user_id=1)
    await on_reset_callback(stale_cancel, stack.app)
    assert "устарело" in stale_cancel.alerts[-1]["text"]

    again = FakeMessage(BTN_RESET)
    await on_menu_button(again, stack.app)
    fresh_confirm = again.answers[-1]["reply_markup"].inline_keyboard[0][0].callback_data
    confirmed = FakeCallback(fresh_confirm, user_id=1)
    await on_reset_callback(confirmed, stack.app)
    assert "Память очищена" in _texts(confirmed.message)
    assert await stack.database.count_facts(1) == 0
    assert await stack.memory.history_count(1) == 0
    assert await stack.memory.get_mode(1) is MemoryMode.SHORT_TERM

    repeated = FakeCallback(fresh_confirm, user_id=1)
    await on_reset_callback(repeated, stack.app)
    assert "устарело" in repeated.alerts[-1]["text"]

    malformed = FakeCallback("rst:broken", user_id=1)
    await on_reset_callback(malformed, stack.app)
    assert "устарело" in malformed.alerts[-1]["text"]
    assert cancel_data.startswith("rst:n:")


async def test_reset_database_error_is_not_reported_as_success(tmp_path):
    stack = await _stack(tmp_path)
    await stack.database.add_fact(1, "Останется, если удаление сломается")
    request = FakeMessage("/reset")
    await cmd_reset(request, stack.app)
    data = request.answers[-1]["reply_markup"].inline_keyboard[0][0].callback_data

    async def fail(_user_id: int) -> int:
        raise DatabaseError()

    stack.database.clear_facts = fail
    callback = FakeCallback(data, user_id=1)
    await on_reset_callback(callback, stack.app)
    rendered = _texts(callback.message)
    assert "Память очищена" not in rendered
    assert "ошибки базы данных" in rendered


async def test_private_guard_database_errors_and_text_edges(tmp_path):
    stack = await _stack(tmp_path)
    group = FakeMessage("/help", chat_type="group")
    for handler in (
        cmd_start,
        cmd_help,
        cmd_stateless,
        cmd_short,
        cmd_long,
        cmd_mode,
        cmd_history,
        cmd_mytheses,
        cmd_stats,
        cmd_reset,
        unknown_command,
    ):
        message = FakeMessage(group.text, chat_type="group")
        await handler(message, stack.app)
        assert "личных сообщениях" in _texts(message)

    anonymous = FakeMessage("/start")
    anonymous.from_user = None
    await cmd_start(anonymous, stack.app)
    await cmd_mode(anonymous, stack.app)
    await on_text(anonymous, stack.app)
    await on_menu_button(anonymous, stack.app)
    assert anonymous.answers == []

    long_turn = format_history([DialogueTurn("а" * 800, "б" * 800)])
    assert "…" in long_turn
    parts = split_for_telegram(("строка\n" * 20) + ("\n" * 30), limit=25)
    assert parts
    assert all(len(part) <= 25 for part in parts)

    missing_page = FakeMessage("/mytheses")
    missing_page.text = None
    await cmd_mytheses(missing_page, stack.app)
    assert "пока пуста" in _texts(missing_page) or "Долгосрочная" in _texts(missing_page)

    callback = FakeCallback("rst:y:1:")
    await on_reset_callback(callback, stack.app)
    assert "устарело" in callback.alerts[-1]["text"]
    callback.from_user = None
    await on_reset_callback(callback, stack.app)

    async def broken(*_args, **_kwargs):
        raise DatabaseError()

    stack.database.get_user_mode = broken
    stack.database.get_or_create_user = broken
    stack.database.count_facts = broken
    stack.database.get_facts = broken
    for handler in (cmd_start, cmd_stateless, cmd_short, cmd_long, cmd_mode, cmd_mytheses, cmd_stats, cmd_reset):
        message = FakeMessage("/cmd")
        await handler(message, stack.app)
        assert "базой данных" in _texts(message)

    menu = FakeMessage(BTN_STATS)
    await on_menu_button(menu, stack.app)
    assert "базой данных" in _texts(menu)

    async def crash(_user_id, _text):
        raise RuntimeError("секрет трассировки")

    stack.assistant.handle_text = crash
    failed = FakeMessage("Привет")
    await on_text(failed, stack.app)
    assert "внутренняя ошибка" in _texts(failed)
    assert "секрет" not in _texts(failed)

    async def db_crash(_user_id, _text):
        raise DatabaseError()

    stack.assistant.handle_text = db_crash
    db_failed = FakeMessage("Привет")
    await on_text(db_failed, stack.app)
    assert "базой данных" in _texts(db_failed)
