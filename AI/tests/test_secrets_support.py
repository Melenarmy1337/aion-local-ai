from __future__ import annotations

import pytest

import aion.secrets_support as secrets_support
from aion.secrets_support import (
    DEFAULT_SECRET_BYTES,
    GeneratedSecret,
    format_generated_secret,
    generate_urlsafe_secret,
    secrets_are_equal,
)


def test_generate_urlsafe_secret_uses_explicit_entropy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def fake_token_urlsafe(random_bytes: int | None = None) -> str:
        calls.append(random_bytes or 0)
        return "secure-url-token"

    monkeypatch.setattr(secrets_support.secrets, "token_urlsafe", fake_token_urlsafe)

    secret = generate_urlsafe_secret(48)

    assert calls == [48]
    assert secret == GeneratedSecret(
        value="secure-url-token",
        random_bytes=48,
        estimated_bits=384,
    )


def test_generate_urlsafe_secret_requires_256_bit_entropy_floor() -> None:
    with pytest.raises(ValueError, match="256 bit"):
        generate_urlsafe_secret(DEFAULT_SECRET_BYTES - 1)


def test_secrets_are_equal_uses_compare_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_compare_digest(left: str, right: str) -> bool:
        calls.append((left, right))
        return left == right

    monkeypatch.setattr(secrets_support.secrets, "compare_digest", fake_compare_digest)

    assert secrets_are_equal("abc", "abc")
    assert not secrets_are_equal("abc", "def")
    assert calls == [("abc", "abc"), ("abc", "def")]


def test_format_generated_secret_includes_env_instructions() -> None:
    output = format_generated_secret(
        GeneratedSecret(value="secure-url-token", random_bytes=32, estimated_bits=256),
        env_name="AION_OPENAI_API_KEY",
    )

    assert "Aion API-Key:" in output
    assert "Entropie-Bytes: 32" in output
    assert "Geschaetzte Entropie: 256 bit" in output
    assert "AION_OPENAI_API_KEY=secure-url-token" in output
    assert "PowerShell: $env:AION_OPENAI_API_KEY='secure-url-token'" in output
