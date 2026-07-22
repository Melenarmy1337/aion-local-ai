from pathlib import Path

import pytest

import aion.serving as serving
from aion.serving import (
    DEFAULT_MAX_REQUEST_BYTES,
    SECURITY_HEADERS,
    OpenAIServingConfig,
    ServingHTTPError,
    authorization_is_valid,
    build_chat_completion_response,
    build_completion_response,
    build_error_response,
    chat_messages_to_prompt,
    estimate_usage_tokens,
    is_loopback_host,
    truncate_at_stop,
    validate_content_length,
    validate_openai_serving_security,
)


def test_completion_response_calls_generator_with_openai_payload_options() -> None:
    calls = {}

    def fake_generator(checkpoint: Path, prompt: str, **kwargs) -> str:
        calls["checkpoint"] = checkpoint
        calls["prompt"] = prompt
        calls["kwargs"] = kwargs
        return "Antwort Ende"

    config = OpenAIServingConfig(
        checkpoint=Path("models/test/checkpoints/latest.pt"),
        model_name="test-model",
        device_choice="cpu",
    )

    response = build_completion_response(
        {
            "model": "client-model-name",
            "prompt": "Hallo",
            "max_tokens": 12,
            "temperature": 0.0,
            "top_p": 0.9,
            "stop": " Ende",
        },
        config,
        generator=fake_generator,
    )

    assert calls["checkpoint"] == config.checkpoint
    assert calls["prompt"] == "Hallo"
    assert calls["kwargs"]["device_choice"] == "cpu"
    assert calls["kwargs"]["max_new_tokens"] == 12
    assert calls["kwargs"]["temperature"] == 0.0
    assert calls["kwargs"]["top_p"] == 0.9
    assert response["model"] == "client-model-name"
    assert response["choices"][0]["text"] == "Antwort"
    assert response["usage"]["total_tokens"] >= 2


def test_chat_completion_formats_messages_as_prompt() -> None:
    prompts = []

    def fake_generator(_checkpoint: Path, prompt: str, **_kwargs) -> str:
        prompts.append(prompt)
        return "Hallo Mensch"

    config = OpenAIServingConfig(checkpoint=Path("checkpoint.pt"))
    response = build_chat_completion_response(
        {
            "messages": [
                {"role": "system", "content": "Kurz antworten."},
                {"role": "user", "content": "Sag hallo."},
            ]
        },
        config,
        generator=fake_generator,
    )

    assert prompts == ["system: Kurz antworten.\nuser: Sag hallo.\nassistant:"]
    assert response["choices"][0]["message"] == {
        "role": "assistant",
        "content": "Hallo Mensch",
    }


def test_chat_prompt_rejects_empty_messages() -> None:
    with pytest.raises(ValueError, match="messages"):
        chat_messages_to_prompt([])


def test_completion_rejects_non_scalar_numeric_options() -> None:
    config = OpenAIServingConfig(checkpoint=Path("checkpoint.pt"))

    with pytest.raises(ValueError, match="max_tokens"):
        build_completion_response(
            {"prompt": "Hallo", "max_tokens": ["zu", "viel"]},
            config,
            generator=lambda _checkpoint, _prompt, **_kwargs: "Antwort",
        )


def test_stop_truncation_accepts_string_and_list() -> None:
    assert truncate_at_stop("abc STOP def", " STOP") == "abc"
    assert truncate_at_stop("abc END STOP", [" STOP", " END"]) == "abc"
    assert truncate_at_stop("abc", None) == "abc"


def test_usage_estimate_is_deterministic() -> None:
    assert estimate_usage_tokens("Hallo  Welt\nKI") == 3


def test_serving_security_headers_are_defined_for_json_api() -> None:
    assert SECURITY_HEADERS["X-Content-Type-Options"] == "nosniff"
    assert SECURITY_HEADERS["Cache-Control"] == "no-store"
    assert "frame-ancestors 'none'" in SECURITY_HEADERS["Content-Security-Policy"]


def test_authorization_accepts_matching_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    comparisons: list[tuple[str, str]] = []

    def fake_secrets_are_equal(token: str, api_key: str) -> bool:
        comparisons.append((token, api_key))
        return token == api_key

    monkeypatch.setattr(serving, "secrets_are_equal", fake_secrets_are_equal)

    assert authorization_is_valid("Bearer secret", "secret")
    assert not authorization_is_valid("Bearer wrong", "secret")
    assert not authorization_is_valid("Basic secret", "secret")
    assert authorization_is_valid(None, None)
    assert comparisons == [("secret", "secret"), ("wrong", "secret")]


def test_content_length_validation_limits_request_body_size() -> None:
    assert validate_content_length("12", DEFAULT_MAX_REQUEST_BYTES) == 12

    with pytest.raises(ServingHTTPError) as invalid:
        validate_content_length("nicht-int", DEFAULT_MAX_REQUEST_BYTES)
    assert invalid.value.status == 400

    with pytest.raises(ServingHTTPError) as too_large:
        validate_content_length(str(DEFAULT_MAX_REQUEST_BYTES + 1), DEFAULT_MAX_REQUEST_BYTES)
    assert too_large.value.status == 413


def test_remote_serving_requires_api_key() -> None:
    config = OpenAIServingConfig(checkpoint=Path("checkpoint.pt"))

    validate_openai_serving_security("127.0.0.1", config)
    validate_openai_serving_security("localhost", config)

    with pytest.raises(ValueError, match="API-Key"):
        validate_openai_serving_security("0.0.0.0", config)


def test_remote_serving_accepts_api_key() -> None:
    config = OpenAIServingConfig(checkpoint=Path("checkpoint.pt"), api_key="secret")

    validate_openai_serving_security("0.0.0.0", config)


def test_loopback_host_detection_is_conservative() -> None:
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("localhost")
    assert is_loopback_host("::1")
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("")


def test_error_response_uses_public_message_only() -> None:
    response = build_error_response("Interner Inferenzfehler.", 500)

    assert response["error"]["message"] == "Interner Inferenzfehler."
    assert response["error"]["type"] == "server_error"
