"""Tests for the Phase 1 review corrections on settings, limits and embedding models (1 and 2)."""

from __future__ import annotations

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

import buildsage
from buildsage.common.errors import ConfigurationError
from buildsage.common.llm import OllamaLLMClient
from buildsage.common.prompting import EvidenceBlock, PromptFramer
from buildsage.common.settings import Settings, load_settings

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "buildsage"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(Settings.model_fields):
        monkeypatch.delenv(name.upper(), raising=False)


# --------------------------------------------------------------------------- OD-7
def test_both_rags_default_to_the_provisionally_approved_model_and_stay_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = load_settings(env_file=None)
    assert s.code_embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.knowledge_embedding_model == "BAAI/bge-small-en-v1.5"
    monkeypatch.setenv("CODE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    changed = load_settings(env_file=None)
    assert changed.code_embedding_model.endswith("all-MiniLM-L6-v2")
    assert changed.knowledge_embedding_model == "BAAI/bge-small-en-v1.5"


_IMPORT_PROBE = """
import importlib, pkgutil, sys
import buildsage
from buildsage.common.settings import load_settings
for info in pkgutil.walk_packages(buildsage.__path__, "buildsage."):
    importlib.import_module(info.name)
load_settings(env_file=None)
print(sorted(m for m in ("sentence_transformers", "torch", "chromadb") if m in sys.modules))
"""


def test_no_model_is_downloaded_or_initialized() -> None:
    # A fresh interpreter: other tests in this process may have loaded these libraries on purpose
    # (for example the Knowledge RAG index tests load chromadb), which says nothing about imports.
    done = subprocess.run(  # noqa: S603 - fixed arguments, the current interpreter, no shell
        [sys.executable, "-c", _IMPORT_PROBE],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]"


def test_the_import_probe_sees_the_packages_in_this_process() -> None:
    # Guard against a probe that silently imports nothing.
    names = [i.name for i in pkgutil.walk_packages(buildsage.__path__, "buildsage.")]
    assert "buildsage.knowledge_rag.index" in names
    assert importlib.import_module("buildsage.common.settings") is not None


def test_the_two_rag_stores_are_separate_directories(tmp_path: Path) -> None:
    s = load_settings(env_file=None)
    assert s.code_index_dir != s.knowledge_index_dir
    for kw in (
        {"code_index_dir": tmp_path / "x", "knowledge_index_dir": tmp_path / "x"},
        {"code_index_dir": tmp_path / "x", "knowledge_index_dir": tmp_path / "x" / "inner"},
        {"code_index_dir": tmp_path / "x" / "inner", "knowledge_index_dir": tmp_path / "x"},
    ):
        with pytest.raises(ConfigurationError, match="separate"):
            load_settings(env_file=None, **kw)
    assert load_settings(
        env_file=None, code_index_dir=tmp_path / "a", knowledge_index_dir=tmp_path / "b"
    )


# --------------------------------------------------------------------------- OD-12 and Q-15
def test_the_health_check_timeout_comes_from_settings() -> None:
    seen: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})

    settings = load_settings(env_file=None, llm_health_timeout_s=2.5)
    client = OllamaLLMClient(settings, transport=httpx.MockTransport(handler))
    assert client.is_available()
    assert seen == [2.5]


def test_the_smallest_useful_cut_comes_from_settings() -> None:
    items = [EvidenceBlock("big", "A" * 5000)]
    probe = PromptFramer(max_prompt_tokens=100_000).frame(instructions="i")
    budget = probe.estimated_tokens + 60

    def truncated(min_bytes: int) -> tuple[str, ...]:
        settings = load_settings(
            env_file=None,
            llm_context_tokens=budget + 1024,
            llm_max_tokens=1024,
            prompt_min_useful_bytes=min_bytes,
        )
        return (
            PromptFramer.from_settings(settings)
            .frame(instructions="i", evidence=items)
            .truncated_ids
        )

    assert truncated(1) == ("big",)  # a tiny cut is fine
    assert truncated(5000) == ()  # the same room is not enough when more must be kept


def test_framer_from_settings_uses_the_prompt_budget() -> None:
    settings = load_settings(env_file=None, llm_context_tokens=3000, llm_max_tokens=500)
    framed = PromptFramer.from_settings(settings).frame(
        instructions="i", evidence=[EvidenceBlock("e", "x" * 100_000)]
    )
    assert framed.estimated_tokens <= settings.prompt_token_budget == 2500


def test_limits_and_timeouts_can_be_changed_without_touching_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overrides = {
        "MAX_LOG_BYTES": "5000",
        "MAX_FILE_BYTES": "2000",
        "MAX_SEGMENTS_PER_JOB": "7",
        "MAX_JOBS_PER_INVESTIGATION": "3",
        "MAX_STEPS": "9",
        "NODE_TIMEOUT_S": "11",
        "GITHUB_TIMEOUT_S": "12",
        "GITHUB_MAX_RETRIES": "1",
        "LLM_TIMEOUT_S": "13",
        "LLM_HEALTH_TIMEOUT_S": "1.5",
        "LLM_MAX_RETRIES": "1",
        "RETRY_BACKOFF_BASE_S": "0.1",
        "RETRY_BACKOFF_MAX_S": "0.2",
        "PROMPT_MIN_USEFUL_BYTES": "10",
    }
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    s = load_settings(env_file=None)
    for key, value in overrides.items():
        assert float(getattr(s, key.lower())) == float(value), key


def test_every_setting_is_documented_in_env_example_and_marked_provisional() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "PROVISIONAL" in text
    assert "OD-12" in text
    assert "OD-7" in text
    for name in Settings.model_fields:
        assert f"{name.upper()}=" in text, name


def test_no_module_other_than_settings_defines_a_timeout_retry_or_backoff_constant() -> None:
    """Limits live in ``Settings``. Business modules must not scatter their own."""
    forbidden = ("TIMEOUT", "RETRIES", "BACKOFF")
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        if path.name == "settings.py":
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            targets = []
            if isinstance(node, ast.Assign):
                targets = [t for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                targets = [node.target]
            offenders.extend(
                f"{path.relative_to(ROOT)}:{t.id}"
                for t in targets
                if any(word in t.id.upper() for word in forbidden)
            )
    assert not offenders, offenders


def test_the_only_numeric_defaults_for_calls_are_in_settings() -> None:
    """``llm.py`` and ``prompting.py`` take every limit from settings or an argument."""
    llm = (SRC / "common" / "llm.py").read_text(encoding="utf-8")
    assert "_HEALTH_TIMEOUT_S" not in llm
    assert "settings.llm_health_timeout_s" in llm
