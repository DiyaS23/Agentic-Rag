"""Secret redaction (OD-16: exact configured values plus token-like patterns).

The :class:`Redactor` is the single place where secrets are removed from text before it reaches
logs, prompts, reports, persisted text, or API error bodies.

Two layers, applied in this order:

1. **Exact values.** Every configured secret (for example the GitHub token) is replaced wherever it
   appears, longest first.
2. **Patterns.** GitHub token prefixes, AWS access key IDs, JWT-like strings, bearer tokens,
   secret-looking ``key=value`` pairs, and PEM private key blocks.

Properties the tests rely on:

* Idempotent: ``redact(redact(x).text).text == redact(x).text`` and the second pass counts zero.
* Normal log lines (stack traces, ``max_tokens=100``, ``unexpected token: Identifier``) are left
  alone.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from buildsage.common.settings import Settings

DEFAULT_PLACEHOLDER: Final = "[REDACTED]"
MIN_SECRET_LENGTH: Final = 4

_KEY_WORDS: Final = (
    r"password|passwd|secret|secret[_-]?key|token|api[_-]?key|access[_-]?key|"
    r"private[_-]?key|client[_-]?secret|credential"
)


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Outcome of one redaction call."""

    text: str
    count: int


class Redactor:
    """Removes secrets from text and reports how many replacements were made.

    Args:
        secrets: Exact secret values to remove. Values shorter than ``MIN_SECRET_LENGTH`` and
            values that occur inside the placeholder are ignored, because they would redact
            ordinary text.
        placeholder: Replacement text. Must not itself look like a secret.
    """

    def __init__(
        self,
        secrets: Iterable[str] = (),
        *,
        placeholder: str = DEFAULT_PLACEHOLDER,
    ) -> None:
        if not placeholder:
            msg = "placeholder must not be empty"
            raise ValueError(msg)
        self._placeholder = placeholder
        unique = {s for s in secrets if len(s) >= MIN_SECRET_LENGTH and s not in placeholder}
        self._secrets = tuple(sorted(unique, key=lambda s: (-len(s), s)))
        ph = re.escape(placeholder)
        # A value that already is the placeholder, a variable reference, a masked value, or a
        # null-ish literal is not a secret. This is what keeps redaction idempotent.
        not_secret = rf"(?!{ph}|[$*<]|(?:null|none|true|false|nil|undefined)\b)"
        self._patterns: tuple[tuple[re.Pattern[str], str], ...] = (
            (
                re.compile(
                    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
                    r"(?:.*?-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|.*\Z)",
                    re.DOTALL,
                ),
                placeholder,
            ),
            (
                re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
                placeholder,
            ),
            (
                re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}"),
                placeholder,
            ),
            (
                re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
                placeholder,
            ),
            (
                re.compile(rf"(?i)\b(Bearer\s+){not_secret}[A-Za-z0-9._~+/-]{{20,}}=*"),
                rf"\1{placeholder}",
            ),
            # "key": "value" (JSON-like). The key itself must be quoted, so a parser message such
            # as ``unexpected token: ';'`` is not treated as a secret.
            (
                re.compile(
                    rf"""(?ix)
                    (["'][A-Za-z0-9_.-]*?(?:{_KEY_WORDS})["']\s*:\s*)
                    (["'])(?!{ph})([^"'\r\n]{{1,500}})\2
                    """
                ),
                rf"\1\2{placeholder}\2",
            ),
            # key="value" (quoted values may contain spaces).
            (
                re.compile(
                    rf"""(?ix)
                    (\b[A-Za-z0-9_.-]*?(?:{_KEY_WORDS})\s*=\s*)
                    (["'])(?!{ph})([^"'\r\n]{{1,500}})\2
                    """
                ),
                rf"\1\2{placeholder}\2",
            ),
            # key=value with any non-empty value.
            (
                re.compile(
                    rf"""(?ix)
                    (\b[A-Za-z0-9_.-]*?(?:{_KEY_WORDS})\s*=\s*)
                    {not_secret}[^\s"'&;,]+
                    """
                ),
                rf"\1{placeholder}",
            ),
            # key: value only when the value looks like a credential (8+ chars with a digit).
            (
                re.compile(
                    rf"""(?ix)
                    (\b[A-Za-z0-9_.-]*?(?:{_KEY_WORDS})\s*:\s*)
                    {not_secret}(?=[^\s"'&;,]*\d)[^\s"'&;,]{{8,}}
                    """
                ),
                rf"\1{placeholder}",
            ),
        )

    @property
    def placeholder(self) -> str:
        """The replacement text."""
        return self._placeholder

    @classmethod
    def from_settings(cls, settings: Settings) -> Redactor:
        """Build a redactor that knows the secrets held in ``settings``."""
        secrets: list[str] = []
        if settings.github_token is not None:
            secrets.append(settings.github_token.get_secret_value())
        return cls(secrets, placeholder=settings.redaction_placeholder)

    def with_secrets(self, secrets: Iterable[str]) -> Redactor:
        """Return a new redactor that also removes ``secrets``."""
        return Redactor((*self._secrets, *secrets), placeholder=self._placeholder)

    def redact(self, text: str) -> RedactionResult:
        """Redact ``text`` and report the number of replacements."""
        count = 0
        for secret in self._secrets:
            occurrences = text.count(secret)
            if occurrences:
                text = text.replace(secret, self._placeholder)
                count += occurrences
        for pattern, replacement in self._patterns:
            text, n = pattern.subn(replacement, text)
            count += n
        return RedactionResult(text=text, count=count)

    def redact_text(self, text: str) -> str:
        """Redact ``text`` and return only the cleaned string."""
        return self.redact(text).text
