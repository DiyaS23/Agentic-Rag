"""Task 12.2: parse and validate knowledge documents.

A document that fails validation is rejected with a stable reason code and the rest of the batch
continues (FR-08.3). Of two documents with the same ``doc_id`` the first *accepted* one
wins. A later one is rejected as ``duplicate_doc_id`` (FR-08.4). An invalid document never blocks a
valid one, so a broken file cannot take an id away from a good file that comes after it.

Reason codes: ``missing_front_matter``, ``invalid_front_matter_json``, ``unknown_field:<name>``,
``missing_field:<name>``, ``invalid_value:<name>``, ``empty_body``, ``too_large``,
``duplicate_doc_id``.

Document content is untrusted. The validator only parses it. Nothing in it is executed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any, Final

from buildsage.contracts.enums import FailureCategory
from buildsage.knowledge_rag.chunking import split_sections
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.models import (
    CATEGORY_VALUES,
    DOC_STATUSES,
    FRONT_MATTER_FIELDS,
    KB_DOC_TYPES,
    REQUIRED_FIELDS,
    DocStatus,
    KbDocType,
    KnowledgeDocument,
    RawDocument,
    Rejection,
)

DOC_ID_PATTERN: Final = re.compile(r"^[A-Z]{2,6}-[A-Z0-9][A-Z0-9-]{0,40}$")


class _Invalid(Exception):  # noqa: N818 - internal control flow carrying a rejection
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def split_front_matter(text: str) -> tuple[str, str]:
    """Split a document into the front-matter text and the body.

    Raises:
        _Invalid: The text does not start with a ``---`` fenced block.
    """
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        raise _Invalid(
            "missing_front_matter", "the document must start with a --- front matter block"
        )
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "\n".join(lines[1:index]), "\n".join(lines[index + 1 :])
    raise _Invalid("missing_front_matter", "the front matter block is not closed with ---")


def _require_str(value: Any, name: str, *, max_chars: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > max_chars:
        raise _Invalid(
            f"invalid_value:{name}",
            f"{name} must be a non-empty text of at most {max_chars} characters",
        )
    return value


def _parse_categories(value: Any) -> tuple[FailureCategory, ...]:
    if not isinstance(value, list) or not value or len(value) > len(CATEGORY_VALUES):
        raise _Invalid("invalid_value:categories", "categories must be a non-empty list")
    if not all(isinstance(v, str) and v in CATEGORY_VALUES for v in value):
        raise _Invalid(
            "invalid_value:categories",
            f"categories must come from the five MVP categories: {', '.join(CATEGORY_VALUES)}",
        )
    if len(set(value)) != len(value):
        raise _Invalid("invalid_value:categories", "categories must not repeat")
    return tuple(FailureCategory(v) for v in value)


def _parse_signatures(value: Any, config: KnowledgeRagConfig) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > config.max_error_signatures:
        raise _Invalid(
            "invalid_value:error_signatures",
            f"error_signatures must be a list of at most {config.max_error_signatures} texts",
        )
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item) > config.max_signature_chars:
            raise _Invalid(
                "invalid_value:error_signatures",
                f"each signature must be a non-empty text of at most "
                f"{config.max_signature_chars} characters",
            )
    return tuple(value)


def parse_document(raw: RawDocument, config: KnowledgeRagConfig) -> KnowledgeDocument | Rejection:
    """Parse and validate one file.

    Args:
        raw: The file as read from disk.
        config: Size bounds.

    Returns:
        The validated document, or a ``Rejection`` that states why it failed.
    """
    doc_id: str | None = None
    try:
        front_text, body = split_front_matter(raw.text)
        try:
            meta = json.loads(front_text)
        except ValueError:
            raise _Invalid(
                "invalid_front_matter_json", "the front matter is not valid JSON"
            ) from None
        if not isinstance(meta, dict):
            raise _Invalid("invalid_front_matter_json", "the front matter must be a JSON object")
        if isinstance(meta.get("doc_id"), str):
            doc_id = meta["doc_id"]
        unknown = sorted(set(meta) - FRONT_MATTER_FIELDS)
        if unknown:
            raise _Invalid(
                f"unknown_field:{unknown[0]}", f"unknown front matter field {unknown[0]!r}"
            )
        for name in REQUIRED_FIELDS:
            if name not in meta:
                raise _Invalid(f"missing_field:{name}", f"required field {name!r} is missing")
        document = _build(meta, body, raw.path, config)
    except _Invalid as exc:
        return Rejection(path=raw.path, doc_id=doc_id, code=exc.code, message=exc.message)
    return document


def _build(
    meta: dict[str, Any], body: str, path: str, config: KnowledgeRagConfig
) -> KnowledgeDocument:
    doc_id = meta["doc_id"]
    if not isinstance(doc_id, str) or not DOC_ID_PATTERN.fullmatch(doc_id):
        raise _Invalid("invalid_value:doc_id", "doc_id must look like KB-UT-003 or INC-2025-010")
    title = _require_str(meta["title"], "title", max_chars=config.max_title_chars)
    doc_type = meta["doc_type"]
    if doc_type not in KB_DOC_TYPES:
        raise _Invalid(
            "invalid_value:doc_type", f"doc_type must be one of {', '.join(KB_DOC_TYPES)}"
        )
    categories = _parse_categories(meta["categories"])
    version = meta["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise _Invalid("invalid_value:version", "version must be an integer of at least 1")
    signatures = _parse_signatures(meta.get("error_signatures", []), config)
    if doc_type in {"incident", "failure_pattern"} and not signatures:
        raise _Invalid(
            "missing_field:error_signatures", f"a {doc_type} needs at least one error signature"
        )
    status = meta.get("status", "active")
    if status not in DOC_STATUSES:
        raise _Invalid("invalid_value:status", f"status must be one of {', '.join(DOC_STATUSES)}")
    if not body.strip() or not split_sections(body):
        raise _Invalid("empty_body", "the document body has no text under any heading")
    if len(body) > config.max_document_chars:
        raise _Invalid(
            "too_large", f"the body has more than {config.max_document_chars} characters"
        )
    kb_type: KbDocType = doc_type
    doc_status: DocStatus = status
    return KnowledgeDocument(
        doc_id=doc_id,
        title=title,
        doc_type=kb_type,
        categories=categories,
        version=version,
        error_signatures=signatures,
        status=doc_status,
        body=body,
        source_path=path,
    )


def validate_documents(
    raws: Iterable[RawDocument], config: KnowledgeRagConfig
) -> tuple[list[KnowledgeDocument], list[Rejection]]:
    """Validate a batch in order.

    Returns:
        The accepted documents (in input order) and every rejection (in input order). Each input
        appears in exactly one of the two lists.
    """
    accepted: list[KnowledgeDocument] = []
    rejected: list[Rejection] = []
    seen: dict[str, str] = {}
    for raw in raws:
        result = parse_document(raw, config)
        if isinstance(result, Rejection):
            rejected.append(result)
        elif result.doc_id in seen:
            rejected.append(
                Rejection(
                    path=raw.path,
                    doc_id=result.doc_id,
                    code="duplicate_doc_id",
                    message=f"doc_id {result.doc_id} was already used by {seen[result.doc_id]}",
                )
            )
        else:
            seen[result.doc_id] = raw.path
            accepted.append(result)
    return accepted, rejected
