"""Клиент OpenRouter с FREE_ONLY, fallback и разбором структурированного ответа.

Повторные запросы SDK отключены (max_retries=0). Собственный fallback
выполняется не больше одного раза и только на заранее проверенную
бесплатную резервную модель. Автоматическая маршрутизация OpenRouter
на другие модели не используется.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from openai import AsyncOpenAI

from config import Settings
from services.exceptions import LLMError
from services.schemas import parse_structured_content

logger = logging.getLogger(__name__)

TEMPERATURE = 0.3

MSG_FREE_SUFFIX = (
    "Запрос отменён: идентификатор модели не помечен как бесплатный (:free)."
)
MSG_FREE_UNKNOWN = (
    "Запрос отменён: модель отсутствует в каталоге OpenRouter, "
    "бесплатность подтвердить нельзя."
)
MSG_FREE_PAID = "Запрос отменён: модель имеет ненулевую стоимость."
MSG_FREE_CATALOG = (
    "Запрос отменён: не удалось подтвердить бесплатность модели по каталогу OpenRouter."
)
MSG_AUTH = "Не удалось авторизоваться в OpenRouter. Проверьте API-ключ."
MSG_FORBIDDEN = "Доступ к языковой модели запрещён."
MSG_RATE_LIMIT = "Превышен лимит запросов к модели. Попробуйте позже."
MSG_UNAVAILABLE = "Сервис языковой модели временно недоступен. Попробуйте позже."
MSG_TIMEOUT = "Превышено время ожидания ответа модели."
MSG_NETWORK = "Сетевая ошибка при обращении к модели. Попробуйте позже."
MSG_EMPTY = "Модель вернула пустой ответ."
MSG_BOTH = "Основная и резервная модели недоступны. Повторите запрос позже."
MSG_FORMAT = "Не удалось разобрать ответ модели. Попробуйте переформулировать запрос."
MSG_NO_KEY = "Не задан OPENROUTER_API_KEY. Запрос к модели не отправлен."
MSG_REFUSAL = (
    "Модель отклонила запрос и не вернула ответ. Факты не сохранены. "
    "Попробуйте переформулировать сообщение."
)
MSG_TRUNCATED_NOTE = "\n\nОтвет обрезан лимитом длины и может быть неполным."
MSG_WRONG_HOST = "Запрос отменён: ключ OpenRouter отправляется только на https://openrouter.ai."

REPAIR_SYSTEM = (
    "Преобразуй текст в один JSON-объект "
    '{"theses": [], "message": "ответ пользователю"}. '
    "Сохрани смысл ответа в поле message. "
    "Если надёжных фактов о пользователе нет, оставь theses пустым. "
    "Не добавляй Markdown и пояснения."
)

_RETRYABLE_STATUSES = {404, 408, 409, 429, 500, 502, 503, 504}


class _Retryable(Exception):
    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class _Fatal(Exception):
    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    pricing_known: bool
    is_free: bool
    supports_structured: bool


@dataclass
class GenerationResult:
    message: str
    theses: list[str]
    theses_trusted: bool
    model: str
    used_fallback: bool


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pricing_status(pricing: Any) -> tuple[bool, bool]:
    """Возвращает (цена известна, модель бесплатна).

    Бесплатность подтверждается только если есть и prompt, и completion,
    оба равны нулю, а любой другой числовой тариф тоже равен нулю.
    Пустое, отсутствующее или нечисловое значение не считается нулём.
    """

    if not isinstance(pricing, dict) or not pricing:
        return False, False
    saw_paid = False
    for key, value in pricing.items():
        if value is None or value == "":
            if key in {"prompt", "completion"}:
                return False, False
            continue
        parsed = _as_float(value)
        if parsed is None:
            return False, False
        if parsed != 0.0:
            saw_paid = True
    prompt = _as_float(pricing.get("prompt"))
    completion = _as_float(pricing.get("completion"))
    if prompt is None or completion is None or "prompt" not in pricing or "completion" not in pricing:
        return (True, False) if saw_paid else (False, False)
    if prompt != 0.0 or completion != 0.0 or saw_paid:
        return True, False
    return True, True


def is_openrouter_base_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and host == "openrouter.ai"


def model_info_from_record(record: dict[str, Any]) -> ModelInfo | None:
    model_id = record.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None
    pricing_known, is_free = pricing_status(record.get("pricing"))
    parameters = record.get("supported_parameters") or []
    supports_structured = isinstance(parameters, list) and "structured_outputs" in parameters
    return ModelInfo(
        model_id=model_id,
        pricing_known=pricing_known,
        is_free=is_free,
        supports_structured=supports_structured,
    )


def parse_catalog(payload: dict[str, Any]) -> dict[str, ModelInfo]:
    data = payload.get("data")
    if not isinstance(data, list):
        raise LLMError(MSG_FREE_CATALOG)
    catalog: dict[str, ModelInfo] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        info = model_info_from_record(item)
        if info is not None:
            catalog[info.model_id] = info
    return catalog


def structured_response_format(max_items: int) -> dict[str, Any]:
    limit = max(0, max_items)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "memory_ai_response",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "theses": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": limit,
                    },
                    "message": {"type": "string"},
                },
                "required": ["theses", "message"],
            },
        },
    }


def _status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int):
        return code
    return None


def _is_timeout(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    return "timeout" in name


def _is_connection(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    return "connection" in name or "network" in name


def classify_api_error(exc: BaseException) -> _Retryable | _Fatal:
    if _is_timeout(exc):
        return _Retryable(MSG_TIMEOUT)
    if _is_connection(exc):
        return _Retryable(MSG_NETWORK)
    status = _status_code(exc)
    if status == 401:
        return _Fatal(MSG_AUTH)
    if status == 402:
        return _Fatal("Запрос отклонён. Обращение к платной модели не выполняется.")
    if status == 403:
        return _Fatal(MSG_FORBIDDEN)
    if status == 429:
        return _Retryable(MSG_RATE_LIMIT)
    if status == 404 or (status is not None and 500 <= status <= 599) or status in _RETRYABLE_STATUSES:
        return _Retryable(MSG_UNAVAILABLE)
    if status is None and _is_connection(exc):
        return _Retryable(MSG_NETWORK)
    return _Fatal(MSG_UNAVAILABLE)


def _response_meta(response: Any) -> tuple[str | None, str | None, str | None]:
    """Текст, finish_reason и refusal. Проверка отказа выполняется после HTTP-ответа."""

    content = _message_content(response)
    choices = getattr(response, "choices", None) or []
    finish_reason = None
    refusal = None
    if choices:
        choice = choices[0]
        raw_finish = getattr(choice, "finish_reason", None)
        if isinstance(raw_finish, str) and raw_finish:
            finish_reason = raw_finish
        message = getattr(choice, "message", None)
        raw_refusal = getattr(message, "refusal", None) if message is not None else None
        if isinstance(raw_refusal, str) and raw_refusal.strip():
            refusal = raw_refusal.strip()
    return content, finish_reason, refusal


def _message_content(response: Any) -> str | None:
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    if message is None:
        return None
    content = getattr(message, "content", None)
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


class LLMClient:
    """Асинхронный клиент chat completions через OpenRouter."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        catalog_fetcher: Any | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = client is None
        self.client = client or AsyncOpenAI(
            api_key=settings.openrouter_api_key or "missing",
            base_url=settings.openrouter_base_url,
            timeout=settings.request_timeout,
            max_retries=0,
            default_headers={
                "HTTP-Referer": "http://localhost",
                "X-Title": "Memory AI",
            },
        )
        self._catalog_fetcher = catalog_fetcher or self._fetch_catalog

    async def aclose(self) -> None:
        if not self._owns_client:
            return
        close = getattr(self.client, "close", None)
        if close is not None:
            await close()

    def _require_openrouter_host(self) -> None:
        if not is_openrouter_base_url(self.settings.openrouter_base_url):
            raise LLMError(MSG_WRONG_HOST)

    async def _fetch_catalog(self) -> dict[str, ModelInfo]:
        self._require_openrouter_host()
        url = f"{self.settings.openrouter_base_url}/models"
        headers = {"Authorization": f"Bearer {self.settings.openrouter_api_key}"}
        try:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout) as http:
                response = await http.get(url, headers=headers)
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:
            logger.error("Catalog request failed error=%s", type(exc).__name__)
            raise LLMError(MSG_FREE_CATALOG) from exc
        if not isinstance(payload, dict):
            raise LLMError(MSG_FREE_CATALOG)
        return parse_catalog(payload)

    def _ensure_allowed(self, catalog: dict[str, ModelInfo], model_id: str) -> ModelInfo:
        if self.settings.free_only and not model_id.endswith(":free"):
            raise LLMError(MSG_FREE_SUFFIX)
        info = catalog.get(model_id)
        if not self.settings.free_only:
            if info is None:
                return ModelInfo(
                    model_id=model_id,
                    pricing_known=False,
                    is_free=False,
                    supports_structured=False,
                )
            return info
        if info is None:
            raise LLMError(MSG_FREE_UNKNOWN)
        if not info.pricing_known or not info.is_free:
            raise LLMError(MSG_FREE_PAID if info.pricing_known else MSG_FREE_UNKNOWN)
        return info

    async def generate(self, messages: list[dict[str, str]], *, structured: bool) -> GenerationResult:
        if not self.settings.openrouter_api_key:
            raise LLMError(MSG_NO_KEY)
        self._require_openrouter_host()
        try:
            catalog = await self._catalog_fetcher()
        except LLMError:
            raise
        except Exception as exc:
            logger.error("Catalog fetch failed error=%s", type(exc).__name__)
            raise LLMError(MSG_FREE_CATALOG) from exc
        if not isinstance(catalog, dict):
            raise LLMError(MSG_FREE_CATALOG)

        primary = self._ensure_allowed(catalog, self.settings.openrouter_model)
        fallback = self._ensure_allowed(catalog, self.settings.openrouter_fallback_model)

        try:
            return await self._attempt(primary, messages, structured=structured, used_fallback=False)
        except _Fatal as exc:
            raise LLMError(exc.user_message) from exc
        except _Retryable as first_error:
            if primary.model_id == fallback.model_id:
                raise LLMError(first_error.user_message) from first_error
            logger.warning(
                "LLM fallback from=%s to=%s reason=%s",
                primary.model_id,
                fallback.model_id,
                type(first_error).__name__,
            )
            try:
                return await self._attempt(
                    fallback,
                    messages,
                    structured=structured,
                    used_fallback=True,
                )
            except _Retryable as second_error:
                logger.error(
                    "LLM fallback failed model=%s error=%s",
                    fallback.model_id,
                    type(second_error).__name__,
                )
                raise LLMError(MSG_BOTH) from second_error
            except _Fatal as second_error:
                raise LLMError(second_error.user_message) from second_error

    async def _attempt(
        self,
        model: ModelInfo,
        messages: list[dict[str, str]],
        *,
        structured: bool,
        used_fallback: bool,
    ) -> GenerationResult:
        use_schema = structured and model.supports_structured
        try:
            raw, returned_model, finish_reason = await self._complete(
                model.model_id,
                messages,
                use_schema=use_schema,
            )
        except _Retryable:
            raise
        except _Fatal:
            raise

        if not structured:
            text = raw.strip()
            if not text:
                raise _Retryable(MSG_EMPTY)
            if finish_reason == "length":
                text += MSG_TRUNCATED_NOTE
            return GenerationResult(
                message=text,
                theses=[],
                theses_trusted=False,
                model=returned_model,
                used_fallback=used_fallback,
            )

        parsed = parse_structured_content(raw)
        if not parsed.ok or parsed.message is None:
            logger.warning("Structured response invalid model=%s; one repair request", model.model_id)
            repaired, repair_model, finish_reason = await self._repair(model.model_id, raw)
            parsed = parse_structured_content(repaired)
            returned_model = repair_model
            if not parsed.ok or parsed.message is None:
                raise _Fatal(MSG_FORMAT)

        message = parsed.message
        theses_trusted = parsed.theses_trusted
        if finish_reason == "length":
            message += MSG_TRUNCATED_NOTE
            theses_trusted = False
        return GenerationResult(
            message=message,
            theses=list(parsed.theses or []),
            theses_trusted=theses_trusted,
            model=returned_model,
            used_fallback=used_fallback,
        )

    async def _repair(self, model_id: str, raw: str) -> tuple[str, str, str | None]:
        messages = [
            {"role": "system", "content": REPAIR_SYSTEM},
            {"role": "user", "content": (raw or "")[:4000]},
        ]
        try:
            return await self._complete(model_id, messages, use_schema=False)
        except _Retryable as exc:
            raise _Fatal(MSG_FORMAT) from exc

    async def _complete(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        *,
        use_schema: bool,
    ) -> tuple[str, str, str | None]:
        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": TEMPERATURE,
            "max_tokens": self.settings.max_output_tokens,
        }
        if use_schema:
            kwargs["response_format"] = structured_response_format(
                self.settings.max_new_facts_per_request
            )
            kwargs["extra_body"] = {"provider": {"require_parameters": True}}

        started = time.perf_counter()
        logger.info("LLM request model=%s structured=%s", model_id, use_schema)
        try:
            response = await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            classified = classify_api_error(exc)
            logger.error(
                "LLM API error model=%s status=%s error=%s",
                model_id,
                _status_code(exc),
                type(exc).__name__,
            )
            if use_schema and _status_code(exc) in {400, 404, 422}:
                logger.warning("Structured outputs unsupported at runtime model=%s", model_id)
                return await self._complete(model_id, messages, use_schema=False)
            raise classified from exc

        duration_ms = int((time.perf_counter() - started) * 1000)
        content, finish_reason, refusal = _response_meta(response)
        logger.info(
            "LLM response model=%s duration_ms=%s finish_reason=%s",
            model_id,
            duration_ms,
            finish_reason,
        )
        if refusal or finish_reason in {"content_filter", "error"}:
            raise _Fatal(MSG_REFUSAL)
        if content is None or not content.strip():
            raise _Retryable(MSG_EMPTY)
        returned = getattr(response, "model", None)
        actual_model = returned if isinstance(returned, str) and returned else model_id
        return content, actual_model, finish_reason
