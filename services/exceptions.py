"""Ошибки приложения с безопасным текстом для пользователя."""


class DatabaseError(Exception):
    """Ошибка SQLite. Пользователю не показываются детали SQL."""

    def __init__(
        self,
        user_message: str = "Не удалось выполнить операцию с базой данных. Попробуйте позже.",
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class ContextLimitError(Exception):
    """Контекст не помещается в заданный символьный лимит."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class LLMError(Exception):
    """Ошибка обращения к модели. Текст уже пригоден для показа пользователю."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message
