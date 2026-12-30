"""Unit tests for the secret redactor (task 1.4)."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from buildsage.common.redaction import DEFAULT_PLACEHOLDER, Redactor

GH_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" * 2  # 40 chars after the prefix
GH_PAT = "github_pat_" + "A1b2C3d4E5f6G7h8I9j0K1_" + "x" * 20
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"
PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n"
    "-----END RSA PRIVATE KEY-----"
)

redactor = Redactor()


@pytest.mark.parametrize(
    ("label", "line", "leaked"),
    [
        ("github classic token", f"Using token {GH_TOKEN} to clone", GH_TOKEN),
        ("github fine-grained pat", f"auth {GH_PAT}", GH_PAT),
        ("aws access key id", f"AWS_ACCESS_KEY_ID {AWS_KEY} loaded", AWS_KEY),
        ("jwt", f"session {JWT} created", JWT),
        ("private key block", f"key:\n{PEM}\nend", "MIIBOgIBAAJBAKj34GkxFhD90vc"),
        ("password kv", "db.password=hunter2", "hunter2"),
        ("env style kv", "GITHUB_TOKEN=abcdef123456", "abcdef123456"),
        ("api key quoted json", '{"api_key": "sk live 123"}', "sk live 123"),
        ("secret yaml with digit", "client_secret: s3cr3tValue9", "s3cr3tValue9"),
        ("bearer header", "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123", "abcdefghijkl"),
    ],
)
def test_each_required_pattern_is_redacted(label: str, line: str, leaked: str) -> None:
    result = redactor.redact(line)
    assert leaked not in result.text, label
    assert DEFAULT_PLACEHOLDER in result.text, label
    assert result.count >= 1, label


def test_tokens_glued_to_other_characters_are_still_redacted() -> None:
    for text in (f"x_{GH_TOKEN}", f"{GH_TOKEN}{'0' * 400}", f"pre{AWS_KEY}", f"a_{JWT}"):
        result = redactor.redact(text)
        assert "a1B2c3D4e5F6g7H8i9J0" not in result.text
        assert AWS_KEY not in result.text
        assert "eyJhbGciOiJ" not in result.text


def test_unterminated_private_key_block_is_redacted_to_the_end() -> None:
    text = "before\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC"
    result = redactor.redact(text)
    assert "MIIEvQ" not in result.text
    assert result.text.startswith("before\n")


def test_configured_secret_values_are_removed_exactly() -> None:
    r = Redactor(["s3cr3t-value-123", "other-secret"])
    result = r.redact("a s3cr3t-value-123 b other-secret c s3cr3t-value-123")
    assert result.text == f"a {DEFAULT_PLACEHOLDER} b {DEFAULT_PLACEHOLDER} c {DEFAULT_PLACEHOLDER}"
    assert result.count == 3


def test_longer_secret_is_replaced_before_its_prefix() -> None:
    r = Redactor(["abcd", "abcdefgh"])
    assert r.redact_text("x abcdefgh y").count("abcd") == 0


def test_very_short_secrets_are_ignored() -> None:
    r = Redactor(["ab", ""])
    assert r.redact("ab cd").count == 0


def test_with_secrets_extends_the_redactor() -> None:
    r = Redactor().with_secrets(["plain-secret-xyz"])
    assert "plain-secret-xyz" not in r.redact_text("value plain-secret-xyz")


@pytest.mark.parametrize(
    "line",
    [
        "2024-05-01T10:00:00.123Z [INFO] Starting build for module order-service",
        'java.lang.NullPointerException: Cannot invoke "Customer.getId()" because "c" is null',
        "\tat com.example.OrderService.createOrder(OrderService.java:42)",
        "error: unexpected token: Identifier",
        "Unexpected token: ';' at line 3",
        "max_tokens=512 temperature=0.0",
        "tokenizer=whitespace",
        "Downloading token-service-1.2.3.jar (1.2 MB)",
        "password policy: strong passwords are required",
        "pwd=/home/runner/work/repo/repo",
        "secret: ${{ secrets.DEPLOY_KEY }}",
        "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}",
        "token=***",
        "Tests run: 12, Failures: 1, Errors: 0, Skipped: 0",
        "docker build -t app:1.0 . failed with exit code 1",
        "Environment variable DB_URL is not set",
    ],
)
def test_normal_log_lines_are_untouched(line: str) -> None:
    result = redactor.redact(line)
    assert result.text == line
    assert result.count == 0


@pytest.mark.parametrize(
    "text",
    [
        f"x {GH_TOKEN} y {AWS_KEY} z {JWT}",
        "password=hunter2 api_key=abc123 'secret': 'topsecret1'",
        f"{PEM}\nafter",
        '{"token": "abc 123 def"} token: abcdefg12345',
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123",
    ],
)
def test_redaction_is_idempotent(text: str) -> None:
    once = redactor.redact(text)
    twice = redactor.redact(once.text)
    assert twice.text == once.text
    assert twice.count == 0


@given(st.text(max_size=300))
def test_idempotent_for_arbitrary_text(text: str) -> None:
    r = Redactor(["configured-secret"])
    once = r.redact(text)
    assert r.redact(once.text).text == once.text


def test_custom_placeholder_is_idempotent() -> None:
    r = Redactor(placeholder="<<hidden>>")
    once = r.redact("password=hunter2 token: abcd1234efgh")
    assert "<<hidden>>" in once.text
    assert r.redact(once.text).text == once.text


def test_empty_placeholder_is_rejected() -> None:
    with pytest.raises(ValueError, match="placeholder"):
        Redactor(placeholder="")
