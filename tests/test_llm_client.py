"""Тесты клиента OpenRouter. Сеть не используется."""

import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from services.exceptions import LLMError
from services.llm_client import (
    LLMClient,
    MSG_AUTH,
    MSG_BOTH,
    MSG_EMPTY,
    MSG_FORBIDDEN,
    MSG_FORMAT,
    MSG_FREE_CATALOG,
    MSG_FREE_PAID,
    MSG_FREE_SUFFIX,
    MSG_FREE_UNKNOWN,
    MSG_NO_KEY,
    MSG_RATE_LIMIT,
    MSG_REFUSAL,
    MSG_TRUNCATED_NOTE,
    MSG_WRONG_HOST,
    TEMPERATURE,
    _message_content,
    parse_catalog,
)
from services.schemas import parse_structured_content
from tests.conftest import FALLBACK, PRIMARY, default_catalog, make_response, make_settings


class StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"http {status_code}")
        self.status_code = status_code


class APITimeoutError(Exception):
    pass


class APIConnectionError(Exception):
    pass


def _client(settings, create, catalog=None) -> tuple[LLMClient, AsyncMock]:
    raw = AsyncMock()
    raw.chat.completions.create = create

    async def fetch():
        return default_catalog() if catalog is None else catalog

    return LLMClient(settings, client=raw, catalog_fetcher=fetch), raw


def _json(message: str, theses: list[str] | None = None) -> str:
    return json.dumps({"theses": [] if theses is None else theses, "message": message}, ensure_ascii=False)


async def test_plain_text_response(settings):
    create = AsyncMock(return_value=make_response("Короткий ответ"))
    llm, raw = _client(settings, create)
    result = await llm.generate([{"role": "user", "content": "Привет"}], structured=False)
    assert result.message == "Короткий ответ"
    assert result.theses_trusted is False
    assert result.used_fallback is False
    kwargs = raw.chat.completions.create.await_args.kwargs
    assert kwargs["model"] == PRIMARY
    assert kwargs["temperature"] == TEMPERATURE
    assert kwargs["max_tokens"] == settings.max_output_tokens
    assert "response_format" not in kwargs
    assert "models" not in kwargs


async def test_valid_structured_response_and_empty_theses(settings):
    create = AsyncMock(return_value=make_response(_json("Буду учитывать", ["Пользователь изучает Python"])))
    llm, raw = _client(settings, create)
    result = await llm.generate([{"role": "user", "content": "Я изучаю Python"}], structured=True)
    assert result.message == "Буду учитывать"
    assert result.theses == ["Пользователь изучает Python"]
    assert result.theses_trusted is True
    schema = raw.chat.completions.create.await_args.kwargs["response_format"]
    assert schema["type"] == "json_schema"
    assert "theses" in schema["json_schema"]["schema"]["required"]
    assert "message" in schema["json_schema"]["schema"]["required"]

    create.return_value = make_response(_json("Хорошо", []))
    empty = await llm.generate([{"role": "user", "content": "Привет"}], structured=True)
    assert empty.theses == []
    assert empty.theses_trusted is True


async def test_markdown_json_missing_fields_and_wrong_types(settings):
    fenced = "```json\n" + _json("Из обёртки", []) + "\n```"
    create = AsyncMock(return_value=make_response(fenced))
    llm, _raw = _client(settings, create)
    parsed = await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert parsed.message == "Из обёртки"

    create.return_value = make_response('{"message": "Только текст"}')
    salvaged = await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert salvaged.message == "Только текст"
    assert salvaged.theses_trusted is False

    create.return_value = make_response('{"message": "Типы", "theses": [1, 2]}')
    wrong = await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert wrong.message == "Типы"
    assert wrong.theses_trusted is False

    create.return_value = make_response('{"theses": [], "message": "   "}')
    create.side_effect = [
        make_response('{"theses": [], "message": "   "}'),
        make_response("всё ещё не json"),
    ]
    with pytest.raises(LLMError, match=MSG_FORMAT):
        await llm.generate([{"role": "user", "content": "x"}], structured=True)


async def test_invalid_json_is_repaired_once(settings):
    create = AsyncMock(
        side_effect=[
            make_response("не json"),
            make_response(_json("Исправлено", [])),
        ]
    )
    llm, raw = _client(settings, create)
    result = await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert result.message == "Исправлено"
    assert raw.chat.completions.create.await_count == 2
    repair_messages = raw.chat.completions.create.await_args_list[1].kwargs["messages"]
    assert repair_messages[0]["role"] == "system"
    assert "response_format" not in raw.chat.completions.create.await_args_list[1].kwargs


async def test_invalid_json_repair_does_not_loop(settings):
    create = AsyncMock(return_value=make_response("nope"))
    llm, raw = _client(settings, create)
    with pytest.raises(LLMError, match=MSG_FORMAT):
        await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert raw.chat.completions.create.await_count == 2


async def test_empty_response_timeout_and_http_errors(settings):
    cases = [
        [make_response(""), make_response("запасной")],
        [SimpleNamespace(choices=[], model=PRIMARY), make_response("после пустых choices")],
        [APITimeoutError(), make_response("после таймаута")],
        [APIConnectionError(), make_response("после сети")],
        [StatusError(429), make_response("после лимита", FALLBACK)],
        [StatusError(500), make_response("после 500", FALLBACK)],
        [StatusError(404), make_response("после 404", FALLBACK)],
    ]
    for side_effect in cases:
        create = AsyncMock(side_effect=side_effect)
        llm, raw = _client(settings, create)
        result = await llm.generate([{"role": "user", "content": "x"}], structured=False)
        assert result.used_fallback is True
        assert result.message
        assert raw.chat.completions.create.await_count == 2
        assert raw.chat.completions.create.await_args_list[1].kwargs["model"] == FALLBACK
    assert MSG_RATE_LIMIT


async def test_authorization_and_forbidden_do_not_fallback(settings):
    for status, message in ((401, MSG_AUTH), (403, MSG_FORBIDDEN), (402, "платн")):
        create = AsyncMock(side_effect=StatusError(status))
        llm, raw = _client(settings, create)
        with pytest.raises(LLMError, match=message):
            await llm.generate([{"role": "user", "content": "x"}], structured=False)
        assert raw.chat.completions.create.await_count == 1


async def test_both_models_unavailable_stops(settings):
    create = AsyncMock(side_effect=[StatusError(500), StatusError(503), StatusError(500)])
    llm, raw = _client(settings, create)
    with pytest.raises(LLMError, match=MSG_BOTH):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    assert raw.chat.completions.create.await_count == 2


async def test_same_model_is_not_called_twice(tmp_path):
    settings = make_settings(
        tmp_path / "memory.db",
        openrouter_model=PRIMARY,
        openrouter_fallback_model=PRIMARY,
    )
    create = AsyncMock(side_effect=StatusError(500))
    llm, raw = _client(settings, create)
    with pytest.raises(LLMError, match="недоступен"):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    assert raw.chat.completions.create.await_count == 1


async def test_free_only_blocks_paid_unknown_and_unmarked_models(settings):
    paid = default_catalog()
    paid[FALLBACK] = type(paid[FALLBACK])(
        model_id=FALLBACK,
        pricing_known=True,
        is_free=False,
        supports_structured=False,
    )
    create = AsyncMock(return_value=make_response("нельзя"))
    llm, raw = _client(settings, create, catalog=paid)
    with pytest.raises(LLMError, match=MSG_FREE_PAID):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    assert raw.chat.completions.create.await_count == 0

    llm, raw = _client(settings, create, catalog={})
    with pytest.raises(LLMError, match=MSG_FREE_UNKNOWN):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    assert raw.chat.completions.create.await_count == 0

    payload = settings.model_dump()
    payload["openrouter_model"] = "openai/gpt-4o"
    unsafe = settings.model_construct(**payload)
    llm = LLMClient(unsafe, client=raw, catalog_fetcher=llm._catalog_fetcher)
    with pytest.raises(LLMError, match=re.escape(MSG_FREE_SUFFIX)):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)


async def test_catalog_failure_and_missing_key_do_not_call_model(settings):
    create = AsyncMock(return_value=make_response("нет"))

    async def broken():
        raise RuntimeError("network down")

    llm = LLMClient(settings, client=AsyncMock(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), catalog_fetcher=broken)
    with pytest.raises(LLMError, match=MSG_FREE_CATALOG):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    create.assert_not_awaited()

    without_key = settings.model_copy(update={"openrouter_api_key": ""})
    llm = LLMClient(without_key, client=AsyncMock(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), catalog_fetcher=broken)
    with pytest.raises(LLMError, match=MSG_NO_KEY):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)


async def test_runtime_structured_output_fallback(settings):
    create = AsyncMock(
        side_effect=[
            StatusError(400),
            make_response(_json("Без схемы", [])),
        ]
    )
    llm, raw = _client(settings, create)
    result = await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert result.message == "Без схемы"
    assert "response_format" in raw.chat.completions.create.await_args_list[0].kwargs
    assert "response_format" not in raw.chat.completions.create.await_args_list[1].kwargs


async def test_model_without_structured_outputs_uses_prompt_json(settings):
    catalog = default_catalog()
    catalog[PRIMARY] = type(catalog[PRIMARY])(
        model_id=PRIMARY,
        pricing_known=True,
        is_free=True,
        supports_structured=False,
    )
    create = AsyncMock(return_value=make_response(_json("Текст", [])))
    llm, raw = _client(settings, create, catalog=catalog)
    result = await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert result.message == "Текст"
    assert "response_format" not in raw.chat.completions.create.await_args.kwargs


def test_parse_catalog_prices_and_parser_edges():
    catalog = parse_catalog(
        {
            "data": [
                {
                    "id": "vendor/paid",
                    "pricing": {"prompt": "0.000002", "completion": "0"},
                    "supported_parameters": ["temperature"],
                },
                {
                    "id": PRIMARY,
                    "pricing": {"prompt": "0", "completion": "0"},
                    "supported_parameters": ["structured_outputs"],
                },
                {"id": "vendor/unknown", "pricing": {}},
                {"id": "vendor/bad-price", "pricing": {"prompt": "free"}},
                {"id": "vendor/missing-completion:free", "pricing": {"prompt": "0"}},
                {
                    "id": "vendor/null-completion:free",
                    "pricing": {"prompt": "0", "completion": None},
                },
                {
                    "id": "vendor/extra-price:free",
                    "pricing": {"prompt": "0", "completion": "0", "request": "0.1"},
                },
                {
                    "id": "vendor/zero-extra:free",
                    "pricing": {"prompt": "0", "completion": "0", "request": "0"},
                },
                {"id": "vendor/only-request:free", "pricing": {"request": "0.2"}},
                {
                    "id": "vendor/blank-extra:free",
                    "pricing": {"prompt": "0", "completion": "0", "image": ""},
                },
            ]
        }
    )
    assert catalog["vendor/paid"].is_free is False
    assert catalog["vendor/paid"].pricing_known is True
    assert catalog[PRIMARY].is_free is True
    assert catalog[PRIMARY].supports_structured is True
    assert catalog["vendor/unknown"].pricing_known is False
    assert catalog["vendor/bad-price"].is_free is False
    assert catalog["vendor/bad-price"].pricing_known is False
    assert catalog["vendor/missing-completion:free"].is_free is False
    assert catalog["vendor/missing-completion:free"].pricing_known is False
    assert catalog["vendor/null-completion:free"].is_free is False
    assert catalog["vendor/extra-price:free"].is_free is False
    assert catalog["vendor/extra-price:free"].pricing_known is True
    assert catalog["vendor/zero-extra:free"].is_free is True
    assert catalog["vendor/only-request:free"].is_free is False
    assert catalog["vendor/only-request:free"].pricing_known is True
    assert catalog["vendor/blank-extra:free"].is_free is True
    assert parse_structured_content("").ok is False
    assert parse_structured_content("не json").ok is False
    assert parse_structured_content('{"message": ""}').ok is False
    assert "__import__" not in (parse_structured_content("__import__('os')").message or "")


def test_message_content_shapes():
    assert _message_content(SimpleNamespace(choices=[])) is None
    assert _message_content(SimpleNamespace(choices=[SimpleNamespace(message=None)])) is None
    parts = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(text="А"), {"text": "Б"}]))]
    )
    assert _message_content(parts) == "АБ"


def test_sdk_retries_disabled(monkeypatch, settings):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def close(self):
            return None

    monkeypatch.setattr("services.llm_client.AsyncOpenAI", FakeClient)
    LLMClient(settings)
    assert captured["max_retries"] == 0
    assert captured["base_url"] == settings.openrouter_base_url
    assert captured["api_key"] == "test-openrouter-key"


async def test_http_catalog_fetch_and_logging_without_secrets(monkeypatch, settings, caplog):
    payload = {
        "data": [
            {
                "id": PRIMARY,
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["structured_outputs", "temperature"],
            },
            {
                "id": FALLBACK,
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["temperature"],
            },
        ]
    }

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    class FakeHttp:
        def __init__(self, *args, **kwargs):
            self.timeout = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, headers=None):
            assert url == "https://openrouter.ai/api/v1/models"
            assert headers["Authorization"] == "Bearer test-openrouter-key"
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeHttp)
    llm = LLMClient(settings, client=AsyncMock())
    catalog = await llm._fetch_catalog()
    assert catalog[PRIMARY].supports_structured is True
    assert catalog[FALLBACK].is_free is True
    assert "test-openrouter-key" not in caplog.text

    class FailingHttp(FakeHttp):
        async def get(self, url, headers=None):
            raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "AsyncClient", FailingHttp)
    with pytest.raises(LLMError, match=MSG_FREE_CATALOG):
        await llm._fetch_catalog()
    assert "test-openrouter-key" not in caplog.text


async def test_missing_completion_price_blocks_generation(settings):
    catalog = default_catalog()
    catalog[PRIMARY] = type(catalog[PRIMARY])(
        model_id=PRIMARY,
        pricing_known=False,
        is_free=False,
        supports_structured=True,
    )
    create = AsyncMock(return_value=make_response("нельзя"))
    llm, raw = _client(settings, create, catalog=catalog)
    with pytest.raises(LLMError, match=MSG_FREE_UNKNOWN):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    raw.chat.completions.create.assert_not_awaited()


async def test_fallback_without_structured_outputs_keeps_json_prompt(settings):
    prompt = [
        {"role": "system", "content": "Верни JSON с полями theses и message."},
        {"role": "user", "content": "Запомни чай"},
    ]
    create = AsyncMock(
        side_effect=[
            StatusError(500),
            make_response(_json("С резервной", [])),
        ]
    )
    llm, raw = _client(settings, create)
    result = await llm.generate(prompt, structured=True)
    assert result.used_fallback is True
    first = raw.chat.completions.create.await_args_list[0].kwargs
    second = raw.chat.completions.create.await_args_list[1].kwargs
    assert first["model"] == PRIMARY
    assert "response_format" in first
    assert second["model"] == FALLBACK
    assert "response_format" not in second
    assert "extra_body" not in second
    assert second["messages"] == prompt
    assert second["temperature"] == TEMPERATURE
    assert second["max_tokens"] == settings.max_output_tokens


async def test_refusal_and_content_filter_do_not_fallback(settings):
    create = AsyncMock(return_value=make_response("", refusal="нельзя"))
    llm, raw = _client(settings, create)
    with pytest.raises(LLMError, match=MSG_REFUSAL):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    assert raw.chat.completions.create.await_count == 1

    create = AsyncMock(
        side_effect=[
            make_response("скрыто", finish_reason="content_filter"),
            make_response("запасной", FALLBACK),
        ]
    )
    llm, raw = _client(settings, create)
    with pytest.raises(LLMError, match=MSG_REFUSAL):
        await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert raw.chat.completions.create.await_count == 1


async def test_truncated_response_is_marked_and_theses_are_not_trusted(settings):
    create = AsyncMock(return_value=make_response("Обрезанный текст", finish_reason="length"))
    llm, _raw = _client(settings, create)
    plain = await llm.generate([{"role": "user", "content": "x"}], structured=False)
    assert plain.message.startswith("Обрезанный текст")
    assert MSG_TRUNCATED_NOTE in plain.message

    create = AsyncMock(
        return_value=make_response(_json("Готово", ["Факт"]), finish_reason="length")
    )
    llm, _raw = _client(settings, create)
    structured = await llm.generate([{"role": "user", "content": "x"}], structured=True)
    assert structured.theses_trusted is False
    assert "Готово" in structured.message
    assert MSG_TRUNCATED_NOTE in structured.message


async def test_api_key_is_not_sent_off_openrouter(settings, monkeypatch):
    payload = settings.model_dump()
    payload["openrouter_base_url"] = "https://evil.example/api/v1"
    unsafe = settings.model_construct(**payload)
    called = {"catalog": False}

    async def fetch():
        called["catalog"] = True
        return default_catalog()

    create = AsyncMock(return_value=make_response("нет"))
    client = AsyncMock()
    client.chat.completions.create = create
    llm = LLMClient(unsafe, client=client, catalog_fetcher=fetch)
    with pytest.raises(LLMError, match=MSG_WRONG_HOST):
        await llm.generate([{"role": "user", "content": "x"}], structured=False)
    assert called["catalog"] is False
    create.assert_not_awaited()

    class Boom:
        def __init__(self, *args, **kwargs):
            raise AssertionError("catalog request must not start")

    monkeypatch.setattr(httpx, "AsyncClient", Boom)
    foreign = settings.model_construct(
        **{**settings.model_dump(), "openrouter_base_url": "http://openrouter.ai.evil.com/v1"}
    )
    blocked = LLMClient(foreign, client=client)
    with pytest.raises(LLMError, match=MSG_WRONG_HOST):
        await blocked._fetch_catalog()


async def test_empty_user_message_constant_is_stable():
    assert MSG_EMPTY
