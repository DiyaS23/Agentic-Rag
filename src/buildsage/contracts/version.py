"""Schema version of the shared contracts.

A breaking change to any model in ``buildsage.contracts`` bumps the major number. Additive,
backward-compatible changes bump the minor number. Both developers must approve the pull request
(see ``CONTRIBUTING.md``).
"""

from __future__ import annotations

from typing import Final

SCHEMA_VERSION: Final = "1.2"
"""Contracts v1. Implemented and ready for joint review, but not formally frozen: the freeze
happens only after Developer A and Developer B have both reviewed and explicitly approved the
files in this package (task 4)."""
# 1.1: added ``GitHubClient.download_repository_archive`` (additive, OD-19).
# 1.2: added optional ``CodeInvestigationInput.evidence_view`` (log evidence view, additive).
