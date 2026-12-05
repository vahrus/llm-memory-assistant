"""Тесты конфигурации. Реальные токены не требуются."""

import logging

import pytest

from config import ConfigError, configure_logging, load_settings


def test_modules_import_without_tokens(monkeypatch):
    for name in (
        "TELEGRAM_BOT_TOKEN",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    import bot.handlers
    import config
    import main
    import services.llm_client
    import storage.database

    assert config.load_settings
    assert main.main
    assert bot.handlers.router
    assert services.llm_client.LLMClient
    assert storage.database.Database


def test_defaults_without_env_file():
    settings = load_settings(environ={}, env_file=None)
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_model == "nvidia/nemotron-3.5-super-vl:free"
    assert settings.openrouter_fallback_model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert settings.free_only is True
    assert settings.default_memory_mode.value == "long_term"
    assert settings.database_path.as_posix() == "data/memory.db"
    assert settings.short_term_max_turns == 20
    assert settings.long_term_max_facts == 50
    assert settings.max_fact_length == 300
    assert settings.max_new_facts_per_request == 5
    assert settings.max_context_chars == 16000
    assert settings.max_user_message_length == 4000
    assert settings.max_output_tokens == 2000
    assert settings.request_timeout == 60
    assert settings.log_level == "INFO"
    assert settings.telegram_bot_token == ""
    assert settings.openrouter_api_key == ""


def test_boolean_and_custom_values():
    settings = load_settings(
        environ={
            "FREE_ONLY": "YES",
            "DEFAULT_MEMORY_MODE": "short_term",
            "SHORT_TERM_MAX_TURNS": "7",
            "REQUEST_TIMEOUT": "12.5",
            "LOG_LEVEL": "warning",
            "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1/",
        },
        env_file=None,
    )
    assert settings.free_only is True
    assert settings.default_memory_mode.value == "short_term"
    assert settings.short_term_max_turns == 7
    assert settings.request_timeout == 12.5
    assert settings.log_level == "WARNING"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"


def test_false_boolean():
    settings = load_settings(
        environ={
            "FREE_ONLY": "off",
            "OPENROUTER_MODEL": "openai/gpt-test",
            "OPENROUTER_FALLBACK_MODEL": "openai/gpt-test",
        },
        env_file=None,
    )
    assert settings.free_only is False
    assert settings.openrouter_model == "openai/gpt-test"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SHORT_TERM_MAX_TURNS", "abc"),
        ("LONG_TERM_MAX_FACTS", "1.5"),
        ("MAX_FACT_LENGTH", ""),
        ("REQUEST_TIMEOUT", "fast"),
    ],
)
def test_invalid_numbers(name, value):
    environ = {name: value} if value != "" else {name: "нет"}
    with pytest.raises(ConfigError, match="числом"):
        load_settings(environ=environ, env_file=None)


def test_non_positive_limits():
    with pytest.raises(ConfigError):
        load_settings(environ={"SHORT_TERM_MAX_TURNS": "0"}, env_file=None)
    with pytest.raises(ConfigError):
        load_settings(environ={"MAX_CONTEXT_CHARS": "-10"}, env_file=None)
    with pytest.raises(ConfigError):
        load_settings(environ={"REQUEST_TIMEOUT": "0"}, env_file=None)


def test_unknown_mode():
    with pytest.raises(ConfigError, match="DEFAULT_MEMORY_MODE"):
        load_settings(environ={"DEFAULT_MEMORY_MODE": "ultra"}, env_file=None)


def test_invalid_bool_and_url_and_log_level():
    with pytest.raises(ConfigError, match="FREE_ONLY"):
        load_settings(environ={"FREE_ONLY": "maybe"}, env_file=None)
    with pytest.raises(ConfigError, match="OPENROUTER_BASE_URL"):
        load_settings(environ={"OPENROUTER_BASE_URL": "ftp://example.com"}, env_file=None)
    with pytest.raises(ConfigError, match="LOG_LEVEL"):
        load_settings(environ={"LOG_LEVEL": "verbose"}, env_file=None)


def test_base_url_is_locked_to_openrouter_https():
    for url in (
        "http://openrouter.ai/api/v1",
        "https://evil.example/api/v1",
        "https://openrouter.ai.evil.com/api/v1",
        "https://user:pass@openrouter.ai.evil.com/api/v1",
    ):
        with pytest.raises(ConfigError, match="openrouter.ai"):
            load_settings(environ={"OPENROUTER_BASE_URL": url}, env_file=None)


def test_free_only_blocks_paid_model_ids():
    with pytest.raises(ConfigError, match=":free"):
        load_settings(
            environ={"FREE_ONLY": "true", "OPENROUTER_MODEL": "openai/gpt-4o"},
            env_file=None,
        )
    with pytest.raises(ConfigError, match=":free"):
        load_settings(
            environ={
                "FREE_ONLY": "true",
                "OPENROUTER_FALLBACK_MODEL": "openai/gpt-4o-mini",
            },
            env_file=None,
        )


def test_auto_routing_is_rejected():
    with pytest.raises(ConfigError):
        load_settings(environ={"OPENROUTER_MODEL": "openrouter/auto"}, env_file=None)


def test_startup_requires_tokens():
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        load_settings(environ={}, env_file=None, require_tokens=True)
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        load_settings(
            environ={"TELEGRAM_BOT_TOKEN": "123:test"},
            env_file=None,
            require_tokens=True,
        )


def test_logging_configuration():
    configure_logging("INFO")
    assert logging.getLogger().level == logging.INFO
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("openai").level == logging.WARNING
