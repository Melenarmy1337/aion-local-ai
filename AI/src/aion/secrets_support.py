"""Generate and compare Aion secrets with cryptographic randomness."""

from __future__ import annotations

import secrets
from dataclasses import dataclass

__all__ = [
    "DEFAULT_SECRET_BYTES",
    "GeneratedSecret",
    "format_generated_secret",
    "generate_urlsafe_secret",
    "secrets_are_equal",
]

DEFAULT_SECRET_BYTES = 32


@dataclass(frozen=True, slots=True)
class GeneratedSecret:
    """Describe a generated URL-safe secret and its entropy budget."""

    value: str
    random_bytes: int
    estimated_bits: int


def generate_urlsafe_secret(random_bytes: int = DEFAULT_SECRET_BYTES) -> GeneratedSecret:
    """Generate a URL-safe secret from explicit OS-backed random bytes."""

    if random_bytes < DEFAULT_SECRET_BYTES:
        raise ValueError(
            f"random_bytes muss mindestens {DEFAULT_SECRET_BYTES} sein, "
            "damit Aion API-Keys nicht unter 256 bit Entropie fallen."
        )
    return GeneratedSecret(
        value=secrets.token_urlsafe(random_bytes),
        random_bytes=random_bytes,
        estimated_bits=random_bytes * 8,
    )


def secrets_are_equal(left: str, right: str) -> bool:
    """Compare two secret strings with timing-attack-resistant equality."""

    return secrets.compare_digest(left, right)


def format_generated_secret(secret: GeneratedSecret, *, env_name: str) -> str:
    """Format a generated secret for direct terminal use without logging it."""

    return "\n".join(
        [
            "Aion API-Key:",
            f"Entropie-Bytes: {secret.random_bytes}",
            f"Geschaetzte Entropie: {secret.estimated_bits} bit",
            f"{env_name}={secret.value}",
            f"PowerShell: $env:{env_name}='{secret.value}'",
            "Hinweis: Den Wert wie ein Passwort behandeln und nicht in Logs oder Git speichern.",
        ]
    )
