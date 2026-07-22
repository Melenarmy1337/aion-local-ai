from __future__ import annotations

import pytest

from aion.twelve_factor import (
    AION_ACTIVITY_LOG_DIR_ENV,
    AION_OPENAI_API_KEY_ENV,
    AION_OPENAI_BACKEND_ENV,
    AION_OPENAI_HOST_ENV,
    AION_OPENAI_PORT_ENV,
    HF_TOKEN_ENV,
    EnvironmentConfigError,
    env_choice,
    env_int,
    env_optional_text,
    env_text,
    format_twelve_factor_config_summary,
)


def test_env_text_prefers_explicit_value_over_environment() -> None:
    environ = {AION_OPENAI_HOST_ENV: "0.0.0.0"}

    value = env_text(AION_OPENAI_HOST_ENV, "127.0.0.1", "localhost", environ=environ)

    assert value == "127.0.0.1"


def test_env_text_uses_environment_before_default() -> None:
    environ = {AION_OPENAI_HOST_ENV: "0.0.0.0"}

    value = env_text(AION_OPENAI_HOST_ENV, None, "127.0.0.1", environ=environ)

    assert value == "0.0.0.0"


def test_env_optional_text_ignores_empty_environment_value() -> None:
    environ = {"AION_OPTIONAL": ""}

    assert env_optional_text("AION_OPTIONAL", None, environ=environ) is None


def test_env_int_validates_environment_value() -> None:
    environ = {AION_OPENAI_PORT_ENV: "9000"}

    value = env_int(AION_OPENAI_PORT_ENV, None, 8000, minimum=1, maximum=65_535, environ=environ)

    assert value == 9000


def test_env_int_rejects_invalid_environment_value() -> None:
    environ = {AION_OPENAI_PORT_ENV: "not-a-port"}

    with pytest.raises(EnvironmentConfigError, match="ganze Zahl"):
        env_int(AION_OPENAI_PORT_ENV, None, 8000, environ=environ)


def test_env_int_rejects_out_of_range_environment_value() -> None:
    environ = {AION_OPENAI_PORT_ENV: "70000"}

    with pytest.raises(EnvironmentConfigError, match="hoechstens 65535"):
        env_int(AION_OPENAI_PORT_ENV, None, 8000, maximum=65_535, environ=environ)


def test_env_choice_returns_canonical_choice() -> None:
    environ = {AION_OPENAI_BACKEND_ENV: "OpenVINO"}

    value = env_choice(
        AION_OPENAI_BACKEND_ENV,
        None,
        "torch",
        choices=["torch", "openvino"],
        environ=environ,
    )

    assert value == "openvino"


def test_env_choice_rejects_unknown_choice() -> None:
    environ = {AION_OPENAI_BACKEND_ENV: "custom"}

    with pytest.raises(EnvironmentConfigError, match="torch, openvino"):
        env_choice(
            AION_OPENAI_BACKEND_ENV,
            None,
            "torch",
            choices=["torch", "openvino"],
            environ=environ,
        )


def test_twelve_factor_summary_reports_runtime_config_and_redacts_tokens() -> None:
    environ = {
        AION_ACTIVITY_LOG_DIR_ENV: "logs/custom",
        AION_OPENAI_API_KEY_ENV: "server-secret",
        AION_OPENAI_HOST_ENV: "0.0.0.0",
        HF_TOKEN_ENV: "secret-token",
    }

    summary = format_twelve_factor_config_summary(environ=environ)

    assert "Twelve-Factor Config:" in summary
    assert f"{AION_ACTIVITY_LOG_DIR_ENV}: gesetzt=logs/custom" in summary
    assert f"{AION_OPENAI_API_KEY_ENV}: gesetzt=[redacted]" in summary
    assert f"{AION_OPENAI_HOST_ENV}: gesetzt=0.0.0.0" in summary
    assert f"{HF_TOKEN_ENV}: gesetzt=[redacted]" in summary
    assert "secret-token" not in summary
    assert "server-secret" not in summary
