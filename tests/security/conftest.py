"""Fixtures of the 18.2 injection tests."""

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Callable
from typing import Any

import pytest


@pytest.fixture
def no_execution(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail loudly if anything tries to start a process or open a network connection."""
    attempts: list[str] = []

    def refuse(name: str) -> Callable[..., Any]:
        def _refuse(*_a: Any, **_k: Any) -> Any:
            attempts.append(name)
            msg = f"{name} was called during an agent run"
            raise AssertionError(msg)

        return _refuse

    for target, name in (
        (subprocess, "Popen"),
        (subprocess, "run"),
        (subprocess, "call"),
        (subprocess, "check_output"),
        (socket, "create_connection"),
    ):
        monkeypatch.setattr(target, name, refuse(f"{target.__name__}.{name}"))
    monkeypatch.setattr(os, "system", refuse("os.system"))
    monkeypatch.setattr(os, "popen", refuse("os.popen"))
    monkeypatch.setattr(socket.socket, "connect", refuse("socket.connect"))
    return attempts
