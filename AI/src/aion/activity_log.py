from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

from aion.json_types import JsonObject, JsonValue
from aion.runtime import project_path
from aion.twelve_factor import AION_ACTIVITY_LOG_DIR_ENV

MAX_ACTIVITY_LOG_FILES = 100
_SENSITIVE_MARKERS = ("token", "password", "secret", "api_key", "apikey", "bearer")


def default_activity_log_dir() -> Path:
    """Return the project-local directory reserved for Aion activity logs."""

    env_log_dir = os.environ.get(AION_ACTIVITY_LOG_DIR_ENV)
    if env_log_dir:
        return Path(env_log_dir).expanduser()
    return project_path("logs")


def is_sensitive_name(name: str) -> bool:
    """Identify labels and command options whose values must not enter a log."""

    normalized = name.lower().replace("-", "_")
    return any(marker in normalized for marker in _SENSITIVE_MARKERS)


def redact_command_arguments(arguments: list[str]) -> list[str]:
    """Keep command structure while hiding values of secret-like CLI options."""

    redacted: list[str] = []
    redact_next = False
    for argument in arguments:
        if redact_next:
            redacted.append("[redacted]")
            redact_next = False
            continue
        if argument.startswith("--"):
            option, separator, _value = argument.partition("=")
            if is_sensitive_name(option):
                if separator:
                    redacted.append(f"{option}=[redacted]")
                else:
                    redacted.append(option)
                    redact_next = True
                continue
        redacted.append(argument)
    return redacted


def _json_value(value: object) -> JsonValue:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


@dataclass(slots=True)
class ActivityLogger:
    """Write structured local audit events and retain only a bounded file history."""

    component: str
    log_dir: Path | None = None
    max_files: int = MAX_ACTIVITY_LOG_FILES
    path: Path = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_files < 1:
            raise ValueError("max_files muss mindestens 1 sein.")
        self.log_dir = self.log_dir or default_activity_log_dir()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        component = re.sub(r"[^a-z0-9_-]+", "-", self.component.lower()).strip("-")
        component = component or "aion"
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
        filename = f"aion_{component}_{timestamp}_{os.getpid()}_{uuid4().hex[:8]}.jsonl"
        self.path = self.log_dir / filename
        self.path.touch(exist_ok=False)
        self._prune_old_files()
        self.record("session_started", process_id=os.getpid())

    def record(self, event: str, **details: object) -> None:
        """Append one machine-readable event without making logging a failure point."""

        payload: JsonObject = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "component": self.component,
            "event": event,
            **{key: _json_value(value) for key, value in details.items()},
        }
        try:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            with self._lock, self.path.open("a", encoding="utf-8") as handle:
                handle.write(encoded + "\n")
        except OSError:
            # A missing or read-only log drive must never stop training or inference.
            return

    def _prune_old_files(self) -> None:
        assert self.log_dir is not None
        try:
            files = sorted(
                self.log_dir.glob("aion_*.jsonl"),
                key=lambda path: (path.stat().st_mtime_ns, path.name),
                reverse=True,
            )
            for path in files[self.max_files :]:
                path.unlink(missing_ok=True)
        except OSError:
            return


class ActivityLogHandler(logging.Handler):
    """Bridge Python LogRecords into Aion's structured activity log."""

    def __init__(self, activity_logger: ActivityLogger) -> None:
        super().__init__()
        self.activity_logger = activity_logger
        self.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            details: dict[str, object] = {
                "logger": record.name,
                "level": record.levelname,
                "message": record.getMessage(),
                "formatted": self.format(record),
                "module": record.module,
                "function": record.funcName,
                "line": record.lineno,
            }
            if record.exc_info:
                formatter = self.formatter or logging.Formatter()
                details["exception"] = formatter.formatException(record.exc_info)
            self.activity_logger.record("python_log", **details)
        except Exception:
            self.handleError(record)


def configure_activity_logging(
    activity_logger: ActivityLogger,
    *,
    logger_name: str = "aion",
    level: int = logging.INFO,
) -> logging.Logger:
    """Attach one ActivityLogHandler to the named logger hierarchy."""

    target_logger = logging.getLogger(logger_name)
    target_logger.setLevel(level)
    target_logger.propagate = True

    for handler in target_logger.handlers:
        if isinstance(handler, ActivityLogHandler) and handler.activity_logger is activity_logger:
            handler.setLevel(level)
            return target_logger

    handler = ActivityLogHandler(activity_logger)
    handler.setLevel(level)
    target_logger.addHandler(handler)
    return target_logger


class ActivityTextStream:
    """Mirror a process text stream into an ActivityLogger one completed line at a time."""

    def __init__(self, stream: TextIO, logger: ActivityLogger, stream_name: str) -> None:
        self._stream = stream
        self._logger = logger
        self._stream_name = stream_name
        self._pending = ""

    def write(self, text: str) -> int:
        written = self._stream.write(text)
        self._pending += text
        self._record_complete_lines()
        return written

    def flush(self) -> None:
        self._stream.flush()
        if self._pending:
            self._logger.record("console_output", stream=self._stream_name, text=self._pending)
            self._pending = ""

    def _record_complete_lines(self) -> None:
        lines = self._pending.splitlines(keepends=True)
        self._pending = ""
        for line in lines:
            if line.endswith(("\n", "\r")):
                text = line.rstrip("\r\n")
                if text:
                    self._logger.record("console_output", stream=self._stream_name, text=text)
            else:
                self._pending = line

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)
