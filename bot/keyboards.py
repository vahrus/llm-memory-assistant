"""Клавиатуры Memory AI."""

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, KeyboardButton, ReplyKeyboardMarkup

BTN_STATELESS = "⚪ Без памяти"
BTN_SHORT = "🔵 Краткосрочная память"
BTN_LONG = "🟢 Долгосрочная память"
BTN_HISTORY = "💬 История диалога"
BTN_FACTS = "📝 Мои факты"
BTN_STATS = "📊 Статистика"
BTN_RESET = "🗑 Очистить память"
BTN_HELP = "ℹ️ Помощь"

BUTTON_TEXTS = {
    BTN_STATELESS,
    BTN_SHORT,
    BTN_LONG,
    BTN_HISTORY,
    BTN_FACTS,
    BTN_STATS,
    BTN_RESET,
    BTN_HELP,
}

RESET_CONFIRM = "Да, очистить"
RESET_CANCEL = "Отмена"


def main_menu_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=BTN_STATELESS), KeyboardButton(text=BTN_SHORT)],
            [KeyboardButton(text=BTN_LONG), KeyboardButton(text=BTN_HISTORY)],
            [KeyboardButton(text=BTN_FACTS), KeyboardButton(text=BTN_STATS)],
            [KeyboardButton(text=BTN_RESET), KeyboardButton(text=BTN_HELP)],
        ],
        resize_keyboard=True,
        is_persistent=True,
    )


def reset_keyboard(user_id: int, token: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=RESET_CONFIRM,
                    callback_data=f"rst:y:{user_id}:{token}",
                ),
                InlineKeyboardButton(
                    text=RESET_CANCEL,
                    callback_data=f"rst:n:{user_id}:{token}",
                ),
            ]
        ]
    )
