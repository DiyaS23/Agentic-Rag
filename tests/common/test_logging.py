"""Unit tests for contextual logging with redaction (task 1.5)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import pytest

from buildsage.common.logging import (
    LOGGER_NAME,
    configure_logging,
    current_context,
    log_context,
)
from buildsage.common.redaction import Redactor
from buildsage.common.settings import Settings, load_settings

TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" * 2


class CaptureHandler(logging.Handler):
    """Stores records and the text each formatter produced."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.lines.append(self.format(record))


@pytest.fixture(autouse=True)
def _restore_buildsage_logger() -> Iterator[None]:
    logger = logging.getLogger(LOGGER_NAME)
    level, propagate, handlers = logger.level, logger.propagate, list(logger.handlers)
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


@pytest.fixture
def settings() -> Settings:
    return load_settings(env_file=None, log_level="DEBUG")


@pytest.fixture
def handler(settings: Settings) -> Iterator[CaptureHandler]:
    h = CaptureHandler()
    configure_logging(settings, handlers=[h])
    yield h
    logging.getLogger(LOGGER_NAME).handlers.clear()


def test_records_carry_the_required_context(handler: CaptureHandler) -> None:
    log = logging.getLogger("buildsage.pipeline.logs")
    with log_context(investigation_id="inv-1", run_id=99, job_id=7, component="log_preprocessing"):
        log.info("segmented job")
    record = handler.records[0]
    assert record.__dict__["investigation_id"] == "inv-1"
    assert record.__dict__["run_id"] == 99
    assert record.__dict__["job_id"] == 7
    assert record.__dict__["component"] == "log_preprocessing"
    assert "inv=inv-1" in handler.lines[0]
    assert "job=7" in handler.lines[0]


def test_missing_context_is_dashes_and_component_falls_back_to_logger_name(
    handler: CaptureHandler,
) -> None:
    logging.getLogger("buildsage.code_rag").info("hello")
    record = handler.records[0]
    assert record.__dict__["investigation_id"] == "-"
    assert record.__dict__["run_id"] == "-"
    assert record.__dict__["component"] == "buildsage.code_rag"


def test_extra_fields_win_over_context(handler: CaptureHandler) -> None:
    with log_context(job_id=1):
        logging.getLogger("buildsage.x").info("m", extra={"job_id": 2})
    assert handler.records[0].__dict__["job_id"] == 2


def test_context_is_restored_after_the_block() -> None:
    with log_context(investigation_id="a"):
        with log_context(investigation_id="b", job_id=3):
            assert current_context()["investigation_id"] == "b"
        assert current_context()["investigation_id"] == "a"
        assert current_context()["job_id"] is None
    assert current_context()["investigation_id"] is None


def test_secrets_are_redacted_before_reaching_the_handler(handler: CaptureHandler) -> None:
    log = logging.getLogger("buildsage.test")
    log.info("token %s used", TOKEN)
    log.warning("auth failed password=hunter2")
    log.error("with extra", extra={"detail": f"key {TOKEN}"})
    try:
        msg = f"failed with {TOKEN}"
        raise RuntimeError(msg)
    except RuntimeError:
        log.exception("call failed")
    everything = "\n".join(handler.lines)
    record_text = "\n".join(
        f"{r.getMessage()}|{r.exc_text}|{r.__dict__.get('detail')}" for r in handler.records
    )
    for text in (everything, record_text):
        assert TOKEN not in text
        assert "hunter2" not in text
    assert "[REDACTED]" in everything
    assert "Traceback" in everything


def test_configured_secret_value_is_redacted(settings: Settings) -> None:
    h = CaptureHandler()
    configure_logging(settings, redactor=Redactor(["my-plain-secret"]), handlers=[h])
    logging.getLogger("buildsage.t").info("value my-plain-secret here")
    assert "my-plain-secret" not in h.lines[0]
    logging.getLogger(LOGGER_NAME).handlers.clear()


def test_every_handler_gets_the_redaction_filter(settings: Settings) -> None:
    handlers = [CaptureHandler(), CaptureHandler(), logging.StreamHandler()]
    configure_logging(settings, handlers=handlers)
    for h in handlers:
        assert any(type(f).__name__ == "RedactionFilter" for f in h.filters)
    logging.getLogger(LOGGER_NAME).handlers.clear()


def test_default_handler_is_filtered(settings: Settings) -> None:
    logger = configure_logging(settings)
    assert logger.handlers
    assert all(
        any(type(f).__name__ == "RedactionFilter" for f in h.filters) for h in logger.handlers
    )
    logger.handlers.clear()


def test_reconfiguring_replaces_old_handlers(settings: Settings) -> None:
    first, second = CaptureHandler(), CaptureHandler()
    configure_logging(settings, handlers=[first])
    logger = configure_logging(settings, handlers=[second])
    assert second in logger.handlers
    assert first not in logger.handlers
    logger.handlers.clear()


def test_buildsage_logger_does_not_propagate_to_unfiltered_root_handlers(
    settings: Settings,
) -> None:
    h = CaptureHandler()
    logger = configure_logging(settings, handlers=[h])
    assert logger.propagate is False
    logger.handlers.clear()


def test_json_format_contains_context_and_redacted_text() -> None:
    s = load_settings(env_file=None, log_json=True, log_level="INFO")
    h = CaptureHandler()
    configure_logging(s, handlers=[h])
    with log_context(investigation_id="inv-9", run_id=5, job_id=6, component="synth"):
        logging.getLogger("buildsage.j").info("token=%s", "abcdef123456")
    data = json.loads(h.lines[0])
    assert data["investigation_id"] == "inv-9"
    assert data["run_id"] == 5
    assert data["job_id"] == 6
    assert data["component"] == "synth"
    assert "abcdef123456" not in data["message"]
    logging.getLogger(LOGGER_NAME).handlers.clear()


def test_level_is_taken_from_settings() -> None:
    s = load_settings(env_file=None, log_level="WARNING")
    h = CaptureHandler()
    logger = configure_logging(s, handlers=[h])
    logging.getLogger("buildsage.lv").info("hidden")
    logging.getLogger("buildsage.lv").warning("shown")
    assert [r.getMessage() for r in h.records] == ["shown"]
    logger.handlers.clear()


def test_malformed_format_arguments_do_not_break_logging(handler: CaptureHandler) -> None:
    logging.getLogger("buildsage.bad").info("needs two %s %s", "only-one")
    assert handler.records
