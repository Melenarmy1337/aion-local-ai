from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

from aion.generate import generate_text
from aion.json_types import JsonObject, JsonValue
from aion.secrets_support import secrets_are_equal

LOGGER = logging.getLogger(__name__)

GenerateCallable = Callable[..., str]
DEFAULT_MAX_REQUEST_BYTES = 1_048_576
SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
}


class ServingHTTPError(ValueError):
    """Represent a user-safe HTTP error raised by the serving layer."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True, slots=True)
class OpenAIServingConfig:
    checkpoint: Path
    model_name: str = "aion-local"
    device_choice: str = "auto"
    cpu_offload_layers: int = 1
    inference_backend: str = "torch"
    openvino_device: str = "AUTO"
    openvino_model_path: Path | None = None
    api_key: str | None = None
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES


def is_loopback_host(host: str) -> bool:
    """Return whether a host string binds only to the local machine."""

    normalized = host.strip().lower()
    return (
        normalized == "localhost"
        or normalized == "::1"
        or normalized.startswith("127.")
        or normalized == "[::1]"
    )


def validate_openai_serving_security(host: str, config: OpenAIServingConfig) -> None:
    """Validate fail-closed serving defaults before the HTTP server starts."""

    if config.max_request_bytes < 1:
        raise ValueError("max_request_bytes muss mindestens 1 sein.")
    if not is_loopback_host(host) and not config.api_key:
        raise ValueError(
            "Remote-Bind fuer serve-openai braucht einen API-Key "
            "(--api-key oder AION_OPENAI_API_KEY)."
        )


def authorization_is_valid(header_value: str | None, api_key: str | None) -> bool:
    """Check an OpenAI-style Bearer token without logging or exposing it."""

    if not api_key:
        return True
    if not header_value:
        return False
    scheme, separator, token = header_value.partition(" ")
    if separator != " " or scheme.lower() != "bearer":
        return False
    return secrets_are_equal(token, api_key)


def validate_content_length(header_value: str | None, max_bytes: int) -> int:
    """Validate Content-Length before reading a request body."""

    if header_value is None:
        raise ServingHTTPError(400, "Content-Length fehlt.")
    try:
        length = int(header_value)
    except ValueError as exc:
        raise ServingHTTPError(400, "Content-Length ist ungueltig.") from exc
    if length < 1:
        raise ServingHTTPError(400, "JSON-Body fehlt.")
    if length > max_bytes:
        raise ServingHTTPError(413, "JSON-Body ist zu gross.")
    return length


def build_error_response(message: str, status: int) -> JsonObject:
    """Build a sanitized OpenAI-style error response."""

    return {
        "error": {
            "message": message,
            "type": "invalid_request_error" if status < 500 else "server_error",
            "code": status,
        }
    }


def estimate_usage_tokens(text: str) -> int:
    """Small deterministic usage estimate for OpenAI-style response metadata."""

    return len([part for part in text.replace("\n", " ").split(" ") if part])


def truncate_at_stop(text: str, stop: JsonValue) -> str:
    if stop is None:
        return text
    stops: list[str]
    if isinstance(stop, str):
        stops = [stop]
    elif isinstance(stop, list):
        stops = [item for item in stop if isinstance(item, str)]
    else:
        return text
    cut = len(text)
    for marker in stops:
        if not marker:
            continue
        index = text.find(marker)
        if index >= 0:
            cut = min(cut, index)
    return text[:cut]


def chat_messages_to_prompt(messages: JsonValue) -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages muss eine nicht-leere Liste sein.")

    lines: list[str] = []
    for item in messages:
        if not isinstance(item, dict):
            raise ValueError("Jede Chat-Nachricht muss ein Objekt sein.")
        role = str(item.get("role", "user")).strip() or "user"
        content = item.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                (
                    str(part.get("text", ""))
                    if isinstance(part, dict) and part.get("type") in {None, "text"}
                    else str(part)
                )
                for part in content
            )
        lines.append(f"{role}: {str(content).strip()}")
    lines.append("assistant:")
    return "\n".join(lines)


def _prompt_list(prompt: JsonValue) -> list[str]:
    if isinstance(prompt, str):
        return [prompt]
    if isinstance(prompt, list) and prompt and all(isinstance(item, str) for item in prompt):
        return [item for item in prompt if isinstance(item, str)]
    raise ValueError("prompt muss ein String oder eine nicht-leere String-Liste sein.")


def _request_int(payload: JsonObject, key: str, default: int) -> int:
    value = payload.get(key, default)
    if value is None or isinstance(value, (bool, list, dict)):
        raise ValueError(f"{key} muss eine Zahl sein.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} muss eine Zahl sein.") from exc
    if parsed < 1:
        raise ValueError(f"{key} muss mindestens 1 sein.")
    return parsed


def _request_float_or_none(payload: JsonObject, key: str) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, (bool, list, dict)):
        raise ValueError(f"{key} muss eine Zahl sein.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} muss eine Zahl sein.") from exc


def _generate_for_prompt(
    prompt: str,
    payload: JsonObject,
    config: OpenAIServingConfig,
    generator: GenerateCallable,
) -> str:
    text = generator(
        config.checkpoint,
        prompt,
        device_choice=config.device_choice,
        cpu_offload_layers=config.cpu_offload_layers,
        max_new_tokens=_request_int(payload, "max_tokens", 80),
        temperature=_request_float_or_none(payload, "temperature"),
        top_p=_request_float_or_none(payload, "top_p"),
        decoding_strategy=str(payload.get("decoding_strategy", "auto")),
        num_beams=_request_int(payload, "num_beams", 1),
        inference_backend=config.inference_backend,
        openvino_device=config.openvino_device,
        openvino_model_path=config.openvino_model_path,
    )
    return truncate_at_stop(text, payload.get("stop"))


def build_completion_response(
    payload: JsonObject,
    config: OpenAIServingConfig,
    *,
    generator: GenerateCallable = generate_text,
) -> JsonObject:
    prompts = _prompt_list(payload.get("prompt", ""))
    choices: list[JsonValue] = []
    prompt_token_count = 0
    completion_token_count = 0
    for index, prompt in enumerate(prompts):
        text = _generate_for_prompt(prompt, payload, config, generator)
        prompt_token_count += estimate_usage_tokens(prompt)
        completion_token_count += estimate_usage_tokens(text)
        choices.append(
            {
                "index": index,
                "text": text,
                "logprobs": None,
                "finish_reason": "stop",
            }
        )

    return {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": str(payload.get("model") or config.model_name),
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_token_count,
            "completion_tokens": completion_token_count,
            "total_tokens": prompt_token_count + completion_token_count,
        },
    }


def build_chat_completion_response(
    payload: JsonObject,
    config: OpenAIServingConfig,
    *,
    generator: GenerateCallable = generate_text,
) -> JsonObject:
    prompt = chat_messages_to_prompt(payload.get("messages"))
    text = _generate_for_prompt(prompt, payload, config, generator)
    prompt_tokens = estimate_usage_tokens(prompt)
    completion_tokens = estimate_usage_tokens(text)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(payload.get("model") or config.model_name),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _json_bytes(payload: JsonObject) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class _AionOpenAIHandler(BaseHTTPRequestHandler):
    server_version = "AionOpenAI/0.1"

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json({"status": "ok"})
            return
        if not self._authorize():
            return
        if self.path == "/v1/models":
            config = self._config()
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": config.model_name,
                            "object": "model",
                            "created": 0,
                            "owned_by": "aion-local",
                        }
                    ],
                }
            )
            return
        self._send_error(404, "Pfad nicht gefunden.")

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorize():
            return
        try:
            payload = self._read_json_payload()
            if self.path == "/v1/completions":
                response = build_completion_response(payload, self._config())
            elif self.path == "/v1/chat/completions":
                response = build_chat_completion_response(payload, self._config())
            else:
                self._send_error(404, "Pfad nicht gefunden.")
                return
        except ServingHTTPError as exc:
            LOGGER.warning("Serving request rejected status=%s path=%s", exc.status, self.path)
            self._send_error(exc.status, exc.message)
            return
        except json.JSONDecodeError:
            LOGGER.warning(
                "Serving request rejected status=400 path=%s reason=invalid_json", self.path
            )
            self._send_error(400, "Ungueltiger JSON-Body.")
            return
        except ValueError as exc:
            LOGGER.warning(
                "Serving request rejected status=400 path=%s reason=%s",
                self.path,
                type(exc).__name__,
            )
            self._send_error(400, str(exc))
            return
        except (OSError, RuntimeError) as exc:
            LOGGER.exception(
                "Serving request failed path=%s error_type=%s",
                self.path,
                type(exc).__name__,
            )
            self._send_error(500, "Interner Inferenzfehler.")
            return

        if payload.get("stream") is True:
            self._send_sse_response(response)
        else:
            self._send_json(response)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _config(self) -> OpenAIServingConfig:
        return self.server.aion_config  # type: ignore[attr-defined,no-any-return]

    def _authorize(self) -> bool:
        if authorization_is_valid(self.headers.get("Authorization"), self._config().api_key):
            return True
        LOGGER.warning("Serving request rejected status=401 path=%s", self.path)
        self._send_error(401, "Autorisierung fehlt oder ist ungueltig.")
        return False

    def _read_json_payload(self) -> JsonObject:
        length = validate_content_length(
            self.headers.get("Content-Length"),
            self._config().max_request_bytes,
        )
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON-Body muss ein Objekt sein.")
        return cast(JsonObject, payload)

    def _send_json(self, payload: JsonObject, status: int = 200) -> None:
        body = _json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, message: str) -> None:
        self._send_json(build_error_response(message, status), status=status)

    def _send_sse_response(self, payload: JsonObject) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        for name, value in SECURITY_HEADERS.items():
            if name != "Cache-Control":
                self.send_header(name, value)
        self.end_headers()
        self.wfile.write(b"data: ")
        self.wfile.write(_json_bytes(payload))
        self.wfile.write(b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


def serve_openai_compatible(
    config: OpenAIServingConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    if port < 1 or port > 65535:
        raise ValueError("port muss zwischen 1 und 65535 liegen.")
    validate_openai_serving_security(host, config)
    server = ThreadingHTTPServer((host, port), _AionOpenAIHandler)
    server.aion_config = config  # type: ignore[attr-defined]
    print(f"Aion OpenAI-kompatibler Server: http://{host}:{port}")
    print("Endpoints: /health, /v1/models, /v1/completions, /v1/chat/completions")
    auth_status = "an" if config.api_key else "aus"
    print(f"Security: max_request_bytes={config.max_request_bytes} auth={auth_status}")
    print("Hinweis: Aion nutzt Single-Process-Inference; vLLM-Batching ist noch Roadmap.")
    try:
        server.serve_forever()
    finally:
        server.server_close()
