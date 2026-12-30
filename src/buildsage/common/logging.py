"""Centralized logging with investigation context and a redaction filter on every handler.

Usage::

    configure_logging(settings)
    with log_context(investigation_id="inv-1", run_id=42, component="classification"):
        logging.getLogger(__name__).info("classified job", extra={"job_id": 7})

Design notes:

* Context lives in :mod:`contextvars`, so it follows the current thread or asyncio task and never
  leaks between concurrent investigations.
* The redaction filter is attached to **handlers**, not loggers. Logger filters do not run for
  records that propagate from child loggers, so a logger-level filter would leave a gap.
* The ``buildsage`` logger does not propagate to the root logger. Records reach only handlers that
  carry the redaction filter.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

from buildsage.common.redaction import Redactor

if TYPE_CHECKING:
    from buildsage.common.settings import Settings

LOGGER_NAME: Final = "buildsage"
CONTEXT_FIELDS: Final = ("investigation_id", "run_id", "job_id", "component")
_MISSING: Final = "-"

_investigation_id: ContextVar[str | None] = ContextVar("buildsage_investigation_id", default=None)
_run_id: ContextVar[int | str | None] = ContextVar("buildsage_run_id", default=None)
_job_id: ContextVar[int | str | None] = ContextVar("buildsage_job_id", default=None)
_component: ContextVar[str | None] = ContextVar("buildsage_component", default=None)

_VARS: Final[dict[str, ContextVar[Any]]] = {
    "investigation_id": _investigation_id,
    "run_id": _run_id,
    "job_id": _job_id,
    "component": _component,
}
_INSTALLED_MARK: Final = "_buildsage_installed"
_STANDARD_ATTRS: Final = frozenset(
    logging.LogRecord("x", 0, "x", 0, "", None, None).__dict__.keys() | {"message", "asctime"}
)


@contextlib.contextmanager
def log_context(
    *,
    investigation_id: str | None = None,
    run_id: int | str | None = None,
    job_id: int | str | None = None,
    component: str | None = None,
) -> Iterator[None]:
    """Bind context values for log records inside the ``with`` block.

    Only the arguments that are passed are changed. Previous values are restored on exit.
    """
    updates = {
        "investigation_id": investigation_id,
        "run_id": run_id,
        "job_id": job_id,
        "component": component,
    }
    tokens = [(_VARS[k], _VARS[k].set(v)) for k, v in updates.items() if v is not None]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def current_context() -> dict[str, str | int | None]:
    """Return the currently bound context values (``None`` where unset)."""
    return {name: var.get() for name, var in _VARS.items()}


class ContextFilter(logging.Filter):
    """Adds ``investigation_id``, ``run_id``, ``job_id`` and ``component`` to every record.

    Values passed explicitly with ``extra=`` win over the bound context. ``component`` falls back
    to the logger name. Missing values are shown as ``-``.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        for name, var in _VARS.items():
            if name in record.__dict__:
                continue
            value = var.get()
            if value is None and name == "component":
                value = record.name
            record.__dict__[name] = _MISSING if value is None else value
        return True


class RedactionFilter(logging.Filter):
    """Redacts secrets from the message, exception text, stack text and extra string fields."""

    def __init__(self, redactor: Redactor) -> None:
        super().__init__()
        self._redactor = redactor

    def filter(self, record: logging.LogRecord) -> bool:
        redact = self._redactor.redact_text
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        record.msg = redact(message)
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        for key, value in list(record.__dict__.items()):
            if key not in _STANDARD_ATTRS and isinstance(value, str):
                record.__dict__[key] = redact(value)
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line with the standard fields and the context fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in CONTEXT_FIELDS:
            payload[name] = record.__dict__.get(name, _MISSING)
        if record.exc_info:
            payload["exception"] = record.exc_text or self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


_TEXT_FORMAT: Final = (
    "%(asctime)s %(levelname)s %(name)s [inv=%(investigation_id)s run=%(run_id)s "
    "job=%(job_id)s comp=%(component)s] %(message)s"
)


def install_filters(handler: logging.Handler, redactor: Redactor) -> None:
    """Attach the context and redaction filters to ``handler`` (idempotent).

    The redaction filter is placed first so that nothing downstream sees the raw text.
    """
    if getattr(handler, _INSTALLED_MARK, False):
        return
    handler.addFilter(ContextFilter())
    handler.filters.insert(0, RedactionFilter(redactor))
    setattr(handler, _INSTALLED_MARK, True)


def configure_logging(
    settings: Settings,
    *,
    redactor: Redactor | None = None,
    handlers: Sequence[logging.Handler] | None = None,
) -> logging.Logger:
    """Configure the ``buildsage`` logger.

    Args:
        settings: Supplies the level, the output format and the secrets to redact.
        redactor: Overrides the redactor built from ``settings``.
        handlers: Handlers to install. Defaults to one stream handler on stderr. Every handler
            receives the context and redaction filters, whatever its origin.

    Returns:
        The configured ``buildsage`` logger. Handlers installed by an earlier call are replaced.
    """
    active = redactor if redactor is not None else Redactor.from_settings(settings)
    logger = logging.getLogger(LOGGER_NAME)
    for old in [h for h in logger.handlers if getattr(h, _INSTALLED_MARK, False)]:
        logger.removeHandler(old)
    chosen = list(handlers) if handlers is not None else [logging.StreamHandler()]
    formatter: logging.Formatter = (
        JsonFormatter() if settings.log_json else logging.Formatter(_TEXT_FORMAT)
    )
    for handler in chosen:
        if handler.formatter is None:
            handler.setFormatter(formatter)
        install_filters(handler, active)
        logger.addHandler(handler)
    # Handlers attached by someone else (for example a test harness) get the filters too, so there
    # is no handler on this logger that can see an unredacted record.
    for existing in logger.handlers:
        install_filters(existing, active)
    logger.setLevel(settings.log_level)
    logger.propagate = False
    return logger
