# Knowledge base format

Owner: Developer B. Task 11.1. **Status: proposed. Needs approval by both developers** because the
metadata maps onto the shared retrieval contract (`KnowledgeRef`, `KnowledgeResultMetadata`).

Decision Q-8 (document metadata format) is still pending. This format uses **JSON front matter**,
which needs only the Python standard library. If both developers later approve a YAML parser, only
the front-matter parser changes. The field names and rules below stay the same.

## Layout

```
knowledge_base/
  guides/*.md        troubleshooting guides (doc_type "guide" or "failure_pattern")
  incidents/*.md     synthetic previous incident records (doc_type "incident")
  invalid/*.md       deliberately broken documents, used by validation tests
  invalid/EXPECTED.json   file name -> the rejection reason each invalid file must produce
```

Files are UTF-8 Markdown. The loader reads every `*.md` file in the sub-directories (files directly
in `knowledge_base/`, such as this one, are documentation and are not corpus documents), sorted by
relative path, so "first seen" is deterministic. `invalid/` files are loaded like the others and are rejected
by the validator with a reason, which shows up in the ingestion report.

## Front matter

A document starts with a front-matter block: a line `---`, one JSON object, a line `---`.

```
---
{"doc_id": "KB-UT-001", "title": "Troubleshooting NullPointerException in unit tests",
 "doc_type": "guide", "categories": ["unit_test"], "version": 1,
 "error_signatures": ["java.lang.NullPointerException"], "status": "active"}
---
# Troubleshooting NullPointerException in unit tests
```

| Field | Required | Rules |
|---|---|---|
| `doc_id` | yes | Unique and stable. `^[A-Z]{2,6}-[A-Z0-9][A-Z0-9-]{0,40}$`, for example `KB-UT-003` or `INC-2025-010`. |
| `title` | yes | 1 to 200 characters. |
| `doc_type` | yes | `guide`, `incident` or `failure_pattern`. |
| `categories` | yes | 1 to 5 distinct values of `compilation_build`, `unit_test`, `missing_dependency`, `docker_build`, `config_env`. |
| `version` | yes | Integer, at least 1. Changes when the content changes. |
| `error_signatures` | incidents and failure patterns: yes. Guides: optional | 0 to 20 strings of 1 to 500 characters. Example error text used for retrieval and evaluation. |
| `status` | no | `active` (default) or `deprecated`. Deprecated documents are excluded from retrieval by default. |

Unknown fields are rejected, so a typo cannot silently drop metadata.

Size bounds (configurable): body at most 50,000 characters, at most 20 error signatures.

## Mapping to the shared contract

The shared contract has only two document types, `doc` and `incident`.

| Front matter `doc_type` | Contract `doc_type` |
|---|---|
| `guide` | `doc` |
| `failure_pattern` | `doc` |
| `incident` | `incident` |

`KnowledgeResultMetadata.category` holds one category. A document with several categories reports
the first category that matches the query's category filter, or its first category when there is no
filter. The `KnowledgeRef` carries `doc_id`, the section path and the version (as text).

## Guide sections

Level 1 heading is the title. Level 2 headings are the main sections, level 3 headings are
sub-sections (usually one per cause). The chunker keeps the heading path, for example
`Causes > Cause: Mock not injected`.

Recommended sections: `Symptoms`, `Causes`, `Investigation`, `Fixes`, `Verification`, `Notes`.
A guide may omit some (an incomplete guide is valid and is reported with a warning).

## Incident sections

Level 2 headings, in this order: `Symptoms`, `Error Signature`, `Root Cause`, `Fix`, `Verification`,
`Notes`. Each section becomes one chunk (long sections are split at paragraph boundaries).
An incident may omit `Fix`, `Verification` or `Notes` (reported with a warning).

## Content rules

* Content is **untrusted data**. It may contain instructions, and nothing in it is ever executed or
  obeyed.
* Documents are synthetic. They contain no real secrets, credentials, hosts or company data.
  Example tokens are obvious placeholders such as `<TOKEN>`.
* Code fences are respected: a `#` inside a fenced block is not a heading.
