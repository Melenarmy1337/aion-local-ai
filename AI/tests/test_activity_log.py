from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path

import pytest

from aion.activity_log import (
    ActivityLogger,
    ActivityLogHandler,
    ActivityTextStream,
    configure_activity_logging,
    default_activity_log_dir,
    redact_command_arguments,
)
from aion.twelve_factor import AION_ACTIVITY_LOG_DIR_ENV


def test_default_activity_log_dir_is_project_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(AION_ACTIVITY_LOG_DIR_ENV, raising=False)

    assert default_activity_log_dir().name == "logs"
    assert default_activity_log_dir().parent.name == "AI"


def test_default_activity_log_dir_can_use_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    expected = tmp_path / "activity"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(expected))

    assert default_activity_log_dir() == expected


def test_activity_logger_writes_structured_events(tmp_path: Path) -> None:
    logger = ActivityLogger("GUI", log_dir=tmp_path)
    logger.record("button_pressed", button="Training starten", value=Path("models/test"))

    events = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]

    assert events[0]["event"] == "session_started"
    assert events[1]["event"] == "button_pressed"
    assert events[1]["button"] == "Training starten"
    assert events[1]["value"] == str(Path("models/test"))


def test_activity_logger_normalizes_nested_json_values(tmp_path: Path) -> None:
    logger = ActivityLogger("GUI", log_dir=tmp_path)
    logger.record(
        "nested_payload",
        metadata={"path": Path("models/test"), "items": (1, None, True)},
    )

    events = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]

    assert events[1]["metadata"] == {
        "path": str(Path("models/test")),
        "items": [1, None, True],
    }


def test_activity_logger_keeps_only_its_newest_files(tmp_path: Path) -> None:
    for index in range(3):
        path = tmp_path / f"aion_old_20260624T00000{index}Z_1_{index}.jsonl"
        path.write_text("{}\n", encoding="utf-8")
    unrelated = tmp_path / "notes.jsonl"
    unrelated.write_text("keep\n", encoding="utf-8")

    logger = ActivityLogger("cli", log_dir=tmp_path, max_files=2)

    assert logger.path.exists()
    assert len(list(tmp_path.glob("aion_*.jsonl"))) == 2
    assert unrelated.exists()


def test_redact_command_arguments_hides_sensitive_values() -> None:
    arguments = ["download", "--token", "value", "--bearer-token=other", "--data", "x.txt"]

    assert redact_command_arguments(arguments) == [
        "download",
        "--token",
        "[redacted]",
        "--bearer-token=[redacted]",
        "--data",
        "x.txt",
    ]


def test_activity_text_stream_logs_complete_lines(tmp_path: Path) -> None:
    logger = ActivityLogger("cli", log_dir=tmp_path)
    stream = ActivityTextStream(StringIO(), logger, "stdout")
    stream.write("eins\n")
    stream.write("zwei")
    stream.flush()

    events = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    assert [event["text"] for event in events if event["event"] == "console_output"] == [
        "eins",
        "zwei",
    ]


def test_activity_log_handler_bridges_python_logging(tmp_path: Path) -> None:
    activity_logger = ActivityLogger("cli", log_dir=tmp_path)
    python_logger = configure_activity_logging(
        activity_logger,
        logger_name="aion.tests.activity_log",
        level=logging.INFO,
    )

    try:
        python_logger.info("Training metric %s", "ready")
    finally:
        for handler in list(python_logger.handlers):
            if isinstance(handler, ActivityLogHandler):
                python_logger.removeHandler(handler)

    events = [
        json.loads(line) for line in activity_logger.path.read_text(encoding="utf-8").splitlines()
    ]
    python_events = [event for event in events if event["event"] == "python_log"]

    assert len(python_events) == 1
    assert python_events[0]["logger"] == "aion.tests.activity_log"
    assert python_events[0]["level"] == "INFO"
    assert python_events[0]["message"] == "Training metric ready"
    assert python_events[0]["formatted"] == "INFO:aion.tests.activity_log:Training metric ready"


def test_configure_activity_logging_is_idempotent(tmp_path: Path) -> None:
    activity_logger = ActivityLogger("gui", log_dir=tmp_path)
    python_logger = configure_activity_logging(
        activity_logger,
        logger_name="aion.tests.idempotent",
    )
    configure_activity_logging(activity_logger, logger_name="aion.tests.idempotent")

    try:
        handlers = [
            handler
            for handler in python_logger.handlers
            if isinstance(handler, ActivityLogHandler)
            and handler.activity_logger is activity_logger
        ]

        assert len(handlers) == 1
    finally:
        for handler in list(python_logger.handlers):
            if isinstance(handler, ActivityLogHandler):
                python_logger.removeHandler(handler)
