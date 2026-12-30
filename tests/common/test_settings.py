"""Unit tests for typed settings (task 1.3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from buildsage.common.errors import ConfigurationError
from buildsage.common.settings import Settings, is_local_host, load_settings

TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" * 2


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(Settings.model_fields):
        monkeypatch.delenv(name.upper(), raising=False)


def test_defaults_match_the_approved_decisions() -> None:
    s = load_settings(env_file=None)
    assert s.ollama_model == "qwen2.5:3b"
    assert s.ollama_fallback_model == "qwen2.5:1.5b"
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.github_token is None
    assert s.github_api_base_url == "https://api.github.com"
    assert s.log_level == "INFO"


def test_thresholds_have_no_hardcoded_default() -> None:
    s = load_settings(env_file=None)
    assert s.code_tau_rel is None
    assert s.code_tau_conf is None
    assert s.knowledge_tau_rel is None
    assert s.knowledge_tau_conf is None


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("LLM_TIMEOUT_S", "45")
    monkeypatch.setenv("CODE_TAU_REL", "0.3")
    monkeypatch.setenv("CODE_TAU_CONF", "0.5")
    monkeypatch.setenv("CODE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    s = load_settings(env_file=None)
    assert s.ollama_model == "qwen2.5:1.5b"
    assert s.llm_timeout_s == 45.0
    assert s.code_tau_rel == 0.3
    assert s.code_tau_conf == 0.5
    assert s.code_embedding_model.endswith("all-MiniLM-L6-v2")
    assert s.knowledge_embedding_model != s.code_embedding_model


def test_env_file_is_loaded(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OLLAMA_MODEL=phi3.5\nUNRELATED=1\n", encoding="utf-8")
    assert load_settings(env_file=env).ollama_model == "phi3.5"


def test_token_is_masked_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    s = load_settings(env_file=None)
    assert s.github_token is not None
    assert s.github_token.get_secret_value() == TOKEN
    for text in (repr(s), str(s), s.model_dump_json(), str(s.model_dump())):
        assert TOKEN not in text


def test_missing_or_blank_token_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_settings(env_file=None).github_token is None
    monkeypatch.setenv("GITHUB_TOKEN", "  ")
    assert load_settings(env_file=None).github_token is None


def test_non_local_llm_host_is_rejected_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example.com:11434")
    with pytest.raises(ConfigurationError, match="local"):
        load_settings(env_file=None)
    monkeypatch.setenv("ALLOW_NON_LOCAL_LLM_HOST", "true")
    assert load_settings(env_file=None).ollama_base_url == "http://example.com:11434"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:11434", True),
        ("http://127.0.0.1:11434", True),
        ("http://[::1]:11434", True),
        ("http://localhost.evil.com", False),
        ("http://192.168.1.5:11434", False),
        ("not a url", False),
    ],
)
def test_is_local_host(url: str, expected: bool) -> None:
    assert is_local_host(url) is expected


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GITHUB_API_BASE_URL", "http://api.github.com"),
        ("GITHUB_API_BASE_URL", "https://user:pw@api.github.com"),
        ("LLM_TIMEOUT_S", "0"),
        ("LLM_TEMPERATURE", "5"),
        ("CODE_TAU_REL", "1.5"),
        ("LLM_MAX_TOKENS", "999999"),
        ("LOG_LEVEL", "LOUD"),
        ("MAX_STEPS", "0"),
    ],
)
def test_invalid_values_fail_at_startup(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as info:
        load_settings(env_file=None)
    assert name.lower() in str(info.value)


def test_invalid_value_is_never_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_API_BASE_URL", "https://user:supersecretpw@api.github.com")
    with pytest.raises(ConfigurationError) as info:
        load_settings(env_file=None)
    assert "supersecretpw" not in str(info.value)


def test_threshold_ordering_is_enforced() -> None:
    with pytest.raises(ConfigurationError, match="tau_conf"):
        load_settings(env_file=None, knowledge_tau_rel=0.6, knowledge_tau_conf=0.4)


def test_output_tokens_must_fit_in_context() -> None:
    with pytest.raises(ConfigurationError, match="llm_max_tokens"):
        load_settings(env_file=None, llm_max_tokens=4096, llm_context_tokens=4096)


def test_prompt_budget_is_context_minus_output() -> None:
    s = load_settings(env_file=None, llm_context_tokens=4096, llm_max_tokens=1000)
    assert s.prompt_token_budget == 3096


def test_empty_fallback_model_disables_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_FALLBACK_MODEL", "")
    assert load_settings(env_file=None).ollama_fallback_model is None


def test_settings_are_immutable() -> None:
    s = load_settings(env_file=None)
    with pytest.raises(ValueError, match="frozen"):
        s.ollama_model = "other"  # type: ignore[misc]


def test_env_example_documents_every_setting() -> None:
    text = (Path(__file__).parents[2] / ".env.example").read_text(encoding="utf-8")
    documented = {
        line.split("=", 1)[0].strip().lower()
        for line in text.splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    assert set(Settings.model_fields) <= documented
