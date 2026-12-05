"""Точка входа Telegram-бота Memory AI."""

from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher

from bot.commands import register_commands
from bot.handlers import AppContext, router
from config import ConfigError, configure_logging, load_settings
from services.assistant import DialogService
from services.llm_client import LLMClient
from services.memory_manager import MemoryManager
from storage.database import Database

logger = logging.getLogger("memory_ai")


async def run() -> None:
    try:
        settings = load_settings(require_tokens=True)
    except ConfigError as exc:
        print(exc.user_message, file=sys.stderr)
        raise SystemExit(1) from exc

    configure_logging(settings.log_level)
    logger.info("Запуск Memory AI")
    database = Database(settings.database_path, default_mode=settings.default_memory_mode)
    await database.initialize()
    memory = MemoryManager(settings, database)
    llm = LLMClient(settings)
    assistant = DialogService(settings, database, memory, llm)
    app = AppContext(database=database, memory=memory, assistant=assistant)

    bot = Bot(token=settings.telegram_bot_token)
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    dispatcher["app"] = app

    try:
        await register_commands(bot)
        logger.info("Команды бота зарегистрированы")
        await dispatcher.start_polling(bot)
    finally:
        await llm.aclose()
        await bot.session.close()
        logger.info("Приложение корректно завершено")


def main() -> None:
    if sys.version_info < (3, 11):
        print("Требуется Python 3.11 или новее.", file=sys.stderr)
        raise SystemExit(1)
    try:
        asyncio.run(run())
    except SystemExit:
        raise
    except KeyboardInterrupt:
        logging.getLogger("memory_ai").info("Остановка по Ctrl+C")
    except Exception as exc:
        logging.getLogger("memory_ai").error("Критическая ошибка запуска error=%s", type(exc).__name__)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
