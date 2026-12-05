"""Обработчики команд и сообщений. Управляющие кнопки не отправляются в LLM."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, Message

from bot.keyboards import (
    BTN_FACTS,
    BTN_HELP,
    BTN_HISTORY,
    BTN_LONG,
    BTN_RESET,
    BTN_SHORT,
    BTN_STATELESS,
    BTN_STATS,
    BUTTON_TEXTS,
    main_menu_keyboard,
    reset_keyboard,
)
from services.assistant import DialogService, StatsView
from services.exceptions import DatabaseError
from services.memory_manager import MemoryManager
from services.schemas import DialogueTurn, MemoryMode
from storage.database import Database

logger = logging.getLogger(__name__)

router = Router(name="memory_ai")

TELEGRAM_MESSAGE_LIMIT = 4000
FACTS_PAGE_SIZE = 10
HISTORY_TEXT_LIMIT = 700

WELCOME = (
    "🧠 Добро пожаловать в Memory AI!\n\n"
    "Я — персональный ИИ-ассистент с управляемой памятью.\n\n"
    "Вы можете выбрать один из трёх режимов общения и проверить, "
    "как память влияет на качество моих ответов."
)

PRIVACY_WARNING = (
    "Сообщения передаются внешнему LLM-провайдеру OpenRouter. "
    "В режиме долгосрочной памяти значимые факты сохраняются локально в SQLite. "
    "Это учебный проект, а не полностью защищённая промышленная система."
)

PRIVATE_ONLY = (
    "Memory AI работает только в личных сообщениях и не показывает память в групповых чатах."
)

RESET_PROMPT = (
    "⚠️ Вы действительно хотите очистить память?\n\n"
    "Будут удалены история текущего диалога и все сохранённые долгосрочные факты.\n\n"
    "Выбранный режим работы сохранится.\n\n"
    "Это действие нельзя отменить."
)

NO_DATA = "Нет данных"


@dataclass
class AppContext:
    database: Database
    memory: MemoryManager
    assistant: DialogService


def split_for_telegram(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Делит длинный текст на части, не превышающие лимит Telegram."""

    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, limit + 1)
        if cut <= 0:
            cut = limit
        chunk = rest[:cut].rstrip("\n")
        if not chunk:
            chunk = rest[:limit]
            cut = limit
        chunks.append(chunk)
        rest = rest[cut:].lstrip("\n")
    return chunks


def _clip(text: str, limit: int = HISTORY_TEXT_LIMIT) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def format_history(turns: list[DialogueTurn]) -> str:
    if not turns:
        return "История диалога пока пуста"
    lines = ["💬 История диалога", ""]
    for index, turn in enumerate(turns, start=1):
        lines.append(f"{index}. Пользователь: {_clip(turn.user_text)}")
        lines.append(f"   Ассистент: {_clip(turn.assistant_text)}")
        lines.append("")
    return "\n".join(lines).rstrip()


def format_facts(
    facts: list[str],
    *,
    total: int,
    page: int,
    pages: int,
    mode: MemoryMode,
) -> str:
    if total == 0:
        text = "Долгосрочная память пока пуста"
    else:
        lines = ["🧠 Долгосрочная память", ""]
        start = (page - 1) * FACTS_PAGE_SIZE
        for offset, fact in enumerate(facts, start=start + 1):
            lines.append(f"{offset}. {fact}")
        lines.append("")
        lines.append(f"Всего сохранено фактов: {total}")
        if pages > 1:
            lines.append(f"Страница {page} из {pages}. Другая страница: /mytheses <номер>")
        text = "\n".join(lines)
    if mode is not MemoryMode.LONG_TERM:
        text += (
            "\n\nВ текущем режиме сохранённые факты не используются при генерации ответов."
        )
    return text


def format_stats(stats: StatsView) -> str:
    moment = NO_DATA
    if stats.last_success_at is not None:
        moment = stats.last_success_at.strftime("%Y-%m-%d %H:%M:%S UTC")
    context = NO_DATA if stats.last_context_chars is None else f"{stats.last_context_chars} символов"
    return "\n".join(
        [
            "📊 Статистика памяти",
            "",
            f"Режим: {stats.mode.title}",
            f"Основная модель: {stats.primary_model}",
            f"Резервная модель: {stats.fallback_model}",
            f"Последняя использованная модель: {stats.last_model or NO_DATA}",
            f"FREE_ONLY: {'включён' if stats.free_only else 'выключен'}",
            f"Пар в краткосрочной памяти: {stats.short_turns}",
            f"Лимит краткосрочной памяти: {stats.short_limit}",
            f"Фактов в SQLite: {stats.fact_count}",
            f"Максимум фактов в промпте: {stats.fact_prompt_limit}",
            f"Время последнего успешного запроса: {moment}",
            f"Размер последнего контекста: {context}",
        ]
    )


def mode_changed_text(mode: MemoryMode, limit: int) -> str:
    if mode is MemoryMode.STATELESS:
        return (
            "⚪ Режим «Без памяти» включён.\n\n"
            "Каждый запрос независим: модели отправляются только базовая инструкция "
            "и текущее сообщение. Предыдущие реплики не передаются.\n\n"
            "Краткосрочная история очищена. Ранее сохранённые долгосрочные факты "
            "не удалены, но не используются."
        )
    if mode is MemoryMode.SHORT_TERM:
        return (
            "🔵 Режим «Краткосрочная память» включён.\n\n"
            f"Модель видит до {limit} последних пар «вопрос — ответ» в оперативной памяти. "
            "После перезапуска приложения эта история исчезнет.\n\n"
            "Долгосрочные факты не используются, новые факты не записываются. "
            "Краткосрочная история очищена, потому что режим изменился."
        )
    return (
        "🟢 Режим «Долгосрочная память» включён.\n\n"
        "Модель видит историю текущего диалога и факты из локальной базы SQLite. "
        "Новые значимые факты сохраняются и снова используются после перезапуска.\n\n"
        "Краткосрочная история очищена из-за смены режима. "
        "Ранее сохранённые долгосрочные факты снова доступны."
    )


def mode_same_text(mode: MemoryMode) -> str:
    return f"Этот режим уже включён: {mode.title}. История диалога не очищена."


def mode_status_text(mode: MemoryMode, limit: int) -> str:
    descriptions = {
        MemoryMode.STATELESS: "Память не используется: у модели только текущее сообщение.",
        MemoryMode.SHORT_TERM: (
            f"Используется только краткосрочная история, не больше {limit} пар. "
            "Факты из SQLite не читаются и не записываются."
        ),
        MemoryMode.LONG_TERM: (
            "Используются краткосрочная история и долгосрочные факты из SQLite. "
            "Факты добавляются в системный промпт."
        ),
    }
    return f"Текущий режим: {mode.title}.\n\n{descriptions[mode]}"


def help_text() -> str:
    return (
        "ℹ️ Справка Memory AI\n\n"
        "Команды:\n"
        "/start — главное меню\n"
        "/stateless — режим без памяти\n"
        "/short — краткосрочная память\n"
        "/long — долгосрочная память\n"
        "/mode — какой режим включён\n"
        "/history — история текущего диалога\n"
        "/mytheses — долгосрочные факты\n"
        "/stats — статистика без запроса к модели\n"
        "/reset — очистка памяти с подтверждением\n"
        "/help — эта справка\n\n"
        "Кнопки меню вызывают те же действия и не отправляются в модель.\n\n"
        f"{PRIVACY_WARNING}\n\n"
        "Очистка памяти удаляет данные приложения. Она не стирает переписку в Telegram "
        "и не гарантирует удаление данных у внешнего LLM-провайдера."
    )


def parse_reset_callback(data: str) -> tuple[str, int, str] | None:
    parts = (data or "").split(":")
    if len(parts) != 4 or parts[0] != "rst" or parts[1] not in {"y", "n"}:
        return None
    if not parts[2].isdigit() or not parts[3]:
        return None
    return parts[1], int(parts[2]), parts[3]


def _page_from_text(text: str | None) -> int:
    if not text:
        return 1
    parts = text.split()
    if len(parts) < 2 or not parts[1].isdigit():
        return 1
    return max(1, int(parts[1]))


def _is_private(event: Message | CallbackQuery) -> bool:
    chat = getattr(event, "chat", None)
    if chat is None:
        message = getattr(event, "message", None)
        chat = getattr(message, "chat", None)
    chat_type = getattr(chat, "type", None)
    return str(chat_type) == "private"


async def send_text(message: Message, text: str, *, with_menu: bool = True) -> None:
    parts = split_for_telegram(text)
    markup = main_menu_keyboard() if with_menu else None
    for index, part in enumerate(parts):
        await message.answer(part, reply_markup=markup if index == len(parts) - 1 else None)


async def _reply_private(message: Message) -> bool:
    if _is_private(message):
        return True
    await message.answer(PRIVATE_ONLY)
    return False


def _user_id(event: Message | CallbackQuery) -> int | None:
    user = getattr(event, "from_user", None)
    if user is None:
        return None
    return int(user.id)


async def _show_start(message: Message, app: AppContext, user_id: int) -> None:
    mode = await app.memory.get_mode(user_id)
    turns = await app.memory.history_count(user_id)
    facts = await app.database.count_facts(user_id)
    text = (
        f"{WELCOME}\n\n"
        f"Текущий режим: {mode.title}\n"
        f"Пар в краткосрочной памяти: {turns}\n"
        f"Сохранённых долгосрочных фактов: {facts}\n\n"
        f"{PRIVACY_WARNING}"
    )
    await send_text(message, text)


async def _apply_mode(message: Message, app: AppContext, user_id: int, mode: MemoryMode) -> None:
    result = await app.memory.set_mode(user_id, mode)
    if result.changed:
        text = mode_changed_text(mode, app.memory.settings.short_term_max_turns)
    else:
        text = mode_same_text(mode)
    await send_text(message, text)


async def _show_history(message: Message, app: AppContext, user_id: int) -> None:
    turns = await app.memory.history(user_id)
    await send_text(message, format_history(turns))


async def _show_facts(message: Message, app: AppContext, user_id: int, page: int) -> None:
    mode = await app.memory.get_mode(user_id)
    total = await app.database.count_facts(user_id)
    pages = max(1, (total + FACTS_PAGE_SIZE - 1) // FACTS_PAGE_SIZE)
    current = min(page, pages)
    offset = (current - 1) * FACTS_PAGE_SIZE
    facts = await app.database.get_facts(user_id, limit=FACTS_PAGE_SIZE, offset=offset)
    await send_text(
        message,
        format_facts(facts, total=total, page=current, pages=pages, mode=mode),
    )


async def _show_stats(message: Message, app: AppContext, user_id: int) -> None:
    stats = await app.assistant.build_stats(user_id)
    await send_text(message, format_stats(stats))


async def _ask_reset(message: Message, app: AppContext, user_id: int) -> None:
    token = await app.memory.issue_reset_token(user_id)
    await message.answer(RESET_PROMPT, reply_markup=reset_keyboard(user_id, token))


async def _show_help(message: Message) -> None:
    await send_text(message, help_text())


@router.message(CommandStart())
async def cmd_start(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        await _show_start(message, app, user_id)
    except DatabaseError as exc:
        logger.error("Database error on /start")
        await message.answer(exc.user_message)


@router.message(Command("help"))
async def cmd_help(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    await _show_help(message)


@router.message(Command("stateless"))
async def cmd_stateless(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        await _apply_mode(message, app, user_id, MemoryMode.STATELESS)
    except DatabaseError as exc:
        logger.error("Database error on mode change")
        await message.answer(exc.user_message)


@router.message(Command("short"))
async def cmd_short(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        await _apply_mode(message, app, user_id, MemoryMode.SHORT_TERM)
    except DatabaseError as exc:
        logger.error("Database error on mode change")
        await message.answer(exc.user_message)


@router.message(Command("long"))
async def cmd_long(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        await _apply_mode(message, app, user_id, MemoryMode.LONG_TERM)
    except DatabaseError as exc:
        logger.error("Database error on mode change")
        await message.answer(exc.user_message)


@router.message(Command("mode"))
async def cmd_mode(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        mode = await app.memory.get_mode(user_id)
        await send_text(message, mode_status_text(mode, app.memory.settings.short_term_max_turns))
    except DatabaseError as exc:
        logger.error("Database error on /mode")
        await message.answer(exc.user_message)


@router.message(Command("history"))
async def cmd_history(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    await _show_history(message, app, user_id)


@router.message(Command("mytheses"))
async def cmd_mytheses(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        await _show_facts(message, app, user_id, _page_from_text(message.text))
    except DatabaseError as exc:
        logger.error("Database error on /mytheses")
        await message.answer(exc.user_message)


@router.message(Command("stats"))
async def cmd_stats(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        await _show_stats(message, app, user_id)
    except DatabaseError as exc:
        logger.error("Database error on /stats")
        await message.answer(exc.user_message)


@router.message(Command("reset"))
async def cmd_reset(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None:
        return
    try:
        await _ask_reset(message, app, user_id)
    except DatabaseError as exc:
        logger.error("Database error on /reset")
        await message.answer(exc.user_message)


@router.message(F.text.in_(BUTTON_TEXTS))
async def on_menu_button(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None or message.text is None:
        return
    mapping = {
        BTN_STATELESS: lambda: _apply_mode(message, app, user_id, MemoryMode.STATELESS),
        BTN_SHORT: lambda: _apply_mode(message, app, user_id, MemoryMode.SHORT_TERM),
        BTN_LONG: lambda: _apply_mode(message, app, user_id, MemoryMode.LONG_TERM),
        BTN_HISTORY: lambda: _show_history(message, app, user_id),
        BTN_FACTS: lambda: _show_facts(message, app, user_id, 1),
        BTN_STATS: lambda: _show_stats(message, app, user_id),
        BTN_RESET: lambda: _ask_reset(message, app, user_id),
        BTN_HELP: lambda: _show_help(message),
    }
    try:
        await mapping[message.text]()
    except DatabaseError as exc:
        logger.error("Database error on menu button")
        await message.answer(exc.user_message)


@router.message(F.text.startswith("/"))
async def unknown_command(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    await message.answer("Неизвестная команда. Откройте /help, чтобы увидеть список команд.")


@router.message(F.text)
async def on_text(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    user_id = _user_id(message)
    if user_id is None or not message.text:
        return
    if message.text.startswith("/"):
        await message.answer("Неизвестная команда. Откройте /help, чтобы увидеть список команд.")
        return
    try:
        reply = await app.assistant.handle_text(user_id, message.text)
    except DatabaseError as exc:
        logger.error("Database error while handling a message")
        reply = exc.user_message
    except Exception as exc:
        logger.error("Unhandled dialog error error=%s", type(exc).__name__)
        reply = "Произошла внутренняя ошибка. Попробуйте ещё раз."
    await send_text(message, reply)


@router.message()
async def on_non_text(message: Message, app: AppContext) -> None:
    if not await _reply_private(message):
        return
    await message.answer(
        "Я принимаю только текстовые сообщения. Фото, стикеры и другие вложения в модель не отправляются."
    )


@router.callback_query(F.data.startswith("rst:"))
async def on_reset_callback(callback: CallbackQuery, app: AppContext) -> None:
    if not _is_private(callback):
        await callback.answer(PRIVATE_ONLY, show_alert=True)
        return
    user_id = _user_id(callback)
    parsed = parse_reset_callback(callback.data or "")
    if user_id is None or parsed is None:
        await callback.answer("Действие устарело.", show_alert=True)
        return
    action, owner_id, token = parsed
    if owner_id != user_id:
        await callback.answer("Это подтверждение принадлежит другому пользователю.", show_alert=True)
        return
    message = callback.message
    try:
        if action == "y":
            confirmed = await app.memory.confirm_reset(user_id, token)
            if not confirmed:
                await callback.answer("Действие устарело.", show_alert=True)
                return
            await callback.answer()
            if message is not None:
                await message.answer(
                    "Память очищена. История диалога и долгосрочные факты удалены. "
                    "Режим работы сохранён."
                )
            return
        cancelled = await app.memory.cancel_reset(user_id, token)
        if not cancelled:
            await callback.answer("Действие устарело.", show_alert=True)
            return
        await callback.answer("Очистка отменена.")
        if message is not None:
            await message.answer("Очистка памяти отменена. Данные сохранены.")
    except DatabaseError:
        logger.error("Database error on reset confirmation")
        await callback.answer()
        if message is not None:
            await message.answer(
                "Не удалось очистить память из-за ошибки базы данных. "
                "Успешная очистка не выполнена. Попробуйте ещё раз."
            )
