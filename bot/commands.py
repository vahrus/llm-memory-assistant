"""Команды, которые регистрируются в меню Telegram."""

from aiogram.types import BotCommand


BOT_COMMANDS: list[BotCommand] = [
    BotCommand(command="start", description="Запуск и главное меню"),
    BotCommand(command="stateless", description="Режим без памяти"),
    BotCommand(command="short", description="Краткосрочная память"),
    BotCommand(command="long", description="Долгосрочная память"),
    BotCommand(command="mode", description="Текущий режим памяти"),
    BotCommand(command="history", description="История текущего диалога"),
    BotCommand(command="mytheses", description="Сохранённые долгосрочные факты"),
    BotCommand(command="stats", description="Статистика памяти"),
    BotCommand(command="reset", description="Очистить память"),
    BotCommand(command="help", description="Справка"),
]


async def register_commands(bot) -> None:
    await bot.set_my_commands(BOT_COMMANDS)
