"""Code Retrieval Component of the Code Investigation Agent (task 15.1, FR-12.1, 12.2, 12.5).

Ownership pending Q-9 (proposed: Developer A).

The component has two steps, both free of file access, network access and execution:

1. :func:`plan_queries` turns ``LogFacts`` and the classification into a :class:`RetrievalPlan`.
   It is a pure, deterministic function. The plan holds, in execution order:

   * **lookups**: exact ``CodeLookupQuery`` objects for the locations the logs name (stack frame
     class and method, the conventional source path of a frame, the failing test, the javac file);
   * **semantic queries**: ``RetrievalQuery`` objects, first one for production code
     (``is_test=False``) and one for test code (``is_test=True``), then category-specific queries
     for build, dependency, container and configuration files.

   Every query carries the repository and commit, so a query can only match one index snapshot
   (FR-06.7). Log text is untrusted: query text has control characters removed, whitespace
   collapsed, and its length capped.

2. :func:`run_plan` runs the plan against any ``Retriever`` plus ``CodeLookup`` and returns a
   :class:`RetrievalOutcome`. Expected conditions never raise; they become data.

Overall status precedence (see :func:`combine_status`), applied to the results that remain after
deduplication and snapshot checks:

1. No result remains and at least one call returned ``error``: ``error``.
2. No result remains and no call errored: ``no_relevant_results``.
3. Results remain and at least one retained result was returned by a call whose own status was
   ``success``: ``success``.
4. Results remain and every call that returned a retained result had status ``low_confidence``:
   ``low_confidence``.

An error next to usable results does not make the overall status ``error``. It is still listed
in ``RetrievalOutcome.errors`` and in ``per_query``. Per-query statuses are kept for task 15.2.

Chunk kinds used for category queries come from ``code_rag.chunking``: ``build`` (POM and Gradle),
``container`` (Dockerfile) and ``config`` (properties, YAML).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Final, Literal

from buildsage.contracts.enums import FailureCategory, RetrievalStatus
from buildsage.contracts.evidence import CodeRef, EvidenceItem
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import (
    FailureClassification,
    LogFacts,
    RepositoryRef,
    StackFrame,
)
from buildsage.contracts.protocols import CodeLookup, CodeLookupQuery
from buildsage.contracts.retrieval import (
    CodeFilters,
    CodeResultMetadata,
    RetrievalQuery,
    RetrievalResponse,
    RetrievalResult,
    Retriever,
)

REGISTERED_BY: Final = "code_retrieval"
"""``registered_by`` value of the evidence items created here."""

QueryKind = Literal["lookup", "semantic", "category"]
"""Execution stage of a query. Earlier stages win when a chunk is found more than once."""

_STAGE_ORDER: Final[dict[str, int]] = {"lookup": 0, "semantic": 1, "category": 2}

_LIBRARY_PREFIXES: Final = (
    "java.",
    "javax.",
    "jakarta.",
    "jdk.",
    "sun.",
    "com.sun.",
    "org.junit.",
    "org.opentest4j.",
    "org.mockito.",
    "org.hamcrest.",
    "org.springframework.",
    "org.apache.",
    "org.gradle.",
    "kotlin.",
    "scala.",
)
_IDENT_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TEST_CLASS_RE: Final = re.compile(r"(Tests?|IT)$")
_SPACE_RE: Final = re.compile(r"\s+")
_MAX_PATH_CHARS: Final = 1024
_MAX_SYMBOL_CHARS: Final = 512


# --------------------------------------------------------------------------------- configuration
@dataclass(frozen=True, slots=True)
class CodeRetrievalConfig:
    """Local tuning values of the component (not shared settings).

    Attributes:
        max_lookups: Maximum number of exact lookups in a plan.
        max_semantic_queries: Maximum number of semantic plus category queries in a plan.
        top_k: Results requested per semantic query.
        lookup_top_k: Results requested per lookup.
        max_query_length: Maximum characters of semantic query text.
    """

    max_lookups: int = 8
    max_semantic_queries: int = 6
    top_k: int = 5
    lookup_top_k: int = 5
    max_query_length: int = 400

    def __post_init__(self) -> None:
        if self.max_lookups < 0 or self.max_semantic_queries < 0:
            raise ValueError("max_lookups and max_semantic_queries must not be negative.")
        if not 1 <= self.top_k <= 100 or not 1 <= self.lookup_top_k <= 100:
            raise ValueError("top_k and lookup_top_k must be in [1, 100].")
        if not 1 <= self.max_query_length <= 8000:
            raise ValueError("max_query_length must be in [1, 8000].")


# --------------------------------------------------------------------------------- data types
@dataclass(frozen=True, slots=True)
class PlannedLookup:
    """One exact lookup and the log fact that caused it (``origin``, plain text).

    ``shared_origins`` lists further log facts that produced the same query. It was run once.
    """

    query: CodeLookupQuery
    origin: str
    shared_origins: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlannedQuery:
    """One semantic query. ``kind`` is ``semantic`` or ``category``; ``label`` names its purpose."""

    query: RetrievalQuery
    kind: QueryKind
    label: str


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    """The deterministic output of :func:`plan_queries`.

    Attributes:
        repository: Repository ``owner/name`` of the snapshot every query targets.
        commit_sha: Commit of that snapshot.
        lookups: Exact lookups, in execution order.
        queries: Semantic queries (production, test) followed by category queries.
        categories: Categories the plan was built for.
    """

    repository: str
    commit_sha: str
    lookups: tuple[PlannedLookup, ...]
    queries: tuple[PlannedQuery, ...]
    categories: tuple[FailureCategory, ...]


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    """Status of one executed query, kept for the agent (task 15.2)."""

    kind: QueryKind
    label: str
    status: RetrievalStatus
    result_count: int
    error: ErrorInfo | None = None


@dataclass(frozen=True, slots=True)
class RetrievedCode:
    """One deduplicated result.

    Attributes:
        result: The result with the best relevance seen for this chunk.
        origin: Kind of the earliest query that returned the chunk.
        label: Label of that query.
        relevance: Best relevance seen for the chunk.
        reference: The chunk's code reference, checked against the queried snapshot.
    """

    result: RetrievalResult
    origin: QueryKind
    label: str
    relevance: float
    reference: CodeRef

    @property
    def chunk_id(self) -> str:
        """The chunk ID."""
        return _chunk_id(self.result)


@dataclass(frozen=True, slots=True)
class NotFoundLookup:
    """A log-named location the index did not contain (input to FR-12.8 mismatches).

    ``origin`` is the log fact (for example a stack frame). ``queries`` are all lookups made for
    it. It is listed only if every one of them answered ``no_relevant_results``.
    """

    origin: str
    queries: tuple[CodeLookupQuery, ...]


@dataclass(frozen=True, slots=True)
class RetrievalFailure:
    """A query that answered with status ``error``."""

    kind: QueryKind
    label: str
    error: ErrorInfo


@dataclass(frozen=True, slots=True)
class DroppedResult:
    """A result that was not used.

    ``reason`` is ``not_code_reference`` (the evidence reference or metadata is not code),
    ``wrong_snapshot`` (another repository or commit) or ``inconsistent_metadata`` (metadata
    disagrees with the reference).
    """

    chunk_id: str
    reason: Literal["not_code_reference", "wrong_snapshot", "inconsistent_metadata"]
    label: str


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    """Everything the agent needs from retrieval."""

    results: tuple[RetrievedCode, ...]
    evidence: tuple[EvidenceItem, ...]
    status: RetrievalStatus
    per_query: tuple[QueryOutcome, ...]
    not_found_lookups: tuple[NotFoundLookup, ...]
    errors: tuple[RetrievalFailure, ...]
    dropped: tuple[DroppedResult, ...]


# --------------------------------------------------------------------------------- sanitizing
def sanitize_text(text: str, max_length: int) -> str:
    """Remove control characters, collapse whitespace and cap the length of untrusted text."""
    cleaned = "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned[:max_length].rstrip()


def _safe_path(path: str | None) -> str | None:
    """A repository-relative POSIX path from untrusted text, or ``None`` if it is unsafe."""
    if not path:
        return None
    path = path.strip()
    if (
        not path
        or len(path) > _MAX_PATH_CHARS
        or path.startswith("/")
        or "\\" in path
        or any(unicodedata.category(c).startswith("C") for c in path)
        or ".." in path.split("/")
    ):
        return None
    return path


# --------------------------------------------------------------------------------- symbol parsing
@dataclass(frozen=True, slots=True)
class _Symbol:
    package_path: str | None
    outer_class: str
    class_name: str
    method_name: str | None


def _method_of(raw: str) -> str | None:
    if raw.startswith("lambda$"):
        parts = raw.split("$")
        raw = parts[1] if len(parts) >= 3 else ""
    if raw in {"", "new", "static"} or not _IDENT_RE.match(raw):
        return None
    return raw


def parse_symbol(symbol: str) -> _Symbol | None:
    """Split ``pkg.Outer$Inner.method`` into its parts.

    The package is dropped from the class name. Inner classes keep the simple inner name for the
    class lookup and the outer name for the file. Anonymous classes (``Outer$1``) and proxy
    suffixes (``$$Enhancer...``) are ignored. A lambda (``lambda$run$0``) maps to its enclosing
    method. Constructors, static initialisers and synthetic accessors give no method.
    """
    text = re.sub(r"\$\$[^.]*", "", symbol.split("(", 1)[0]).strip()
    if not text or len(text) > _MAX_SYMBOL_CHARS:
        return None
    qualified, dot, raw_method = text.rpartition(".")
    if not dot:
        qualified, raw_method = text, ""
    segments = [s for s in qualified.split(".") if s]
    split = next((i for i, s in enumerate(segments) if not s[:1].islower()), len(segments))
    package, classes = segments[:split], segments[split:]
    if not classes:
        return None
    outer = classes[0].split("$", 1)[0]
    inner_names = [p for p in classes[-1].split("$") if p and not p.isdigit()]
    if not inner_names or not _IDENT_RE.match(outer) or not _IDENT_RE.match(inner_names[-1]):
        return None
    return _Symbol(
        package_path="/".join(package) or None,
        outer_class=outer,
        class_name=inner_names[-1],
        method_name=_method_of(raw_method) if raw_method else None,
    )


def _is_library(symbol: str | None) -> bool:
    return symbol is not None and symbol.startswith(_LIBRARY_PREFIXES)


def _is_test_class(name: str) -> bool:
    return bool(_TEST_CLASS_RE.search(name)) or name.startswith("Test")


def _is_test_frame(frame: StackFrame) -> bool:
    parsed = parse_symbol(frame.symbol) if frame.symbol else None
    if parsed is not None:
        return _is_test_class(parsed.outer_class)
    return bool(frame.file) and _is_test_class((frame.file or "").rsplit("/", 1)[-1][:-5])


# --------------------------------------------------------------------------------- planning
def _lookup(
    repository: RepositoryRef,
    commit_sha: str,
    top_k: int,
    *,
    class_name: str | None = None,
    method_name: str | None = None,
    path: str | None = None,
) -> CodeLookupQuery | None:
    if not (class_name or method_name or path):
        return None
    return CodeLookupQuery(
        repository=repository,
        commit_sha=commit_sha,
        class_name=class_name,
        method_name=method_name,
        path=path,
        top_k=top_k,
    )


def _frame_origin(frame: StackFrame) -> str:
    where = f"{frame.file}:{frame.line}" if frame.file and frame.line else (frame.file or "?")
    return sanitize_text(f"stack_frame {frame.symbol or '?'} ({where})", 300)


def _frame_lookups(
    frame: StackFrame, repository: RepositoryRef, commit_sha: str, top_k: int
) -> list[CodeLookupQuery]:
    file = frame.file.strip() if frame.file else None
    found: list[CodeLookupQuery | None] = []
    parsed = parse_symbol(frame.symbol) if frame.symbol else None
    if file and "/" in file:
        # A compiler location: already a repository-relative path.
        found.append(_lookup(repository, commit_sha, top_k, path=_safe_path(file)))
    if parsed is not None:
        found.append(
            _lookup(
                repository,
                commit_sha,
                top_k,
                class_name=parsed.class_name,
                method_name=parsed.method_name,
            )
        )
        if parsed.package_path and not (file and "/" in file):
            root = "src/test/java" if _is_test_class(parsed.outer_class) else "src/main/java"
            name = file if file and file.endswith(".java") else f"{parsed.outer_class}.java"
            found.append(
                _lookup(
                    repository,
                    commit_sha,
                    top_k,
                    path=_safe_path(f"{root}/{parsed.package_path}/{name}"),
                )
            )
    elif file and "/" not in file and file.endswith(".java") and _IDENT_RE.match(file[:-5]):
        found.append(_lookup(repository, commit_sha, top_k, class_name=file[:-5]))
    return [q for q in found if q is not None]


def _plan_lookups(
    facts: LogFacts, repository: RepositoryRef, commit_sha: str, config: CodeRetrievalConfig
) -> tuple[PlannedLookup, ...]:
    """Order: the top application frame, the failing test, then the other application frames."""
    frames = [f for f in facts.stack_frames if not _is_library(f.symbol)]
    groups: list[tuple[str, list[CodeLookupQuery]]] = []
    top_k = config.lookup_top_k
    if frames:
        groups.append(
            (_frame_origin(frames[0]), _frame_lookups(frames[0], repository, commit_sha, top_k))
        )
    if facts.failing_test:
        test = parse_symbol(facts.failing_test)
        query = (
            _lookup(
                repository,
                commit_sha,
                top_k,
                class_name=test.class_name,
                method_name=test.method_name,
            )
            if test is not None
            else None
        )
        if test is not None and query is not None:
            # The failing test and its own stack frame are one location: share the origin.
            same = next(
                (
                    f
                    for f in frames
                    if (p := parse_symbol(f.symbol) if f.symbol else None) is not None
                    and (p.class_name, p.method_name) == (test.class_name, test.method_name)
                ),
                None,
            )
            origin = _frame_origin(same) if same else f"failing_test {facts.failing_test}"
            groups.append((sanitize_text(origin, 300), [query]))
    for frame in frames[1:]:
        groups.append((_frame_origin(frame), _frame_lookups(frame, repository, commit_sha, top_k)))
    keys: dict[tuple[str | None, str | None, str | None], int] = {}
    planned: list[PlannedLookup] = []
    for origin, queries in groups:
        for query in queries:
            key = (query.class_name, query.method_name, query.path)
            if key in keys:
                known = planned[keys[key]]
                if origin != known.origin and origin not in known.shared_origins:
                    planned[keys[key]] = PlannedLookup(
                        known.query, known.origin, (*known.shared_origins, origin)
                    )
            elif len(planned) < config.max_lookups:
                keys[key] = len(planned)
                planned.append(PlannedLookup(query=query, origin=origin))
    return tuple(planned)


def _compiler_path(facts: LogFacts) -> str | None:
    for frame in facts.stack_frames:
        if frame.file and "/" in frame.file:
            return _safe_path(frame.file)
    return None


def _simple_exception(facts: LogFacts) -> str | None:
    return facts.exception_type.rsplit(".", 1)[-1] if facts.exception_type else None


def _join(parts: list[str | None], max_length: int) -> str:
    return sanitize_text(" ".join(p for p in parts if p), max_length)


def _frame_names(frames: list[StackFrame], *, tests: bool) -> list[str]:
    names: list[str] = []
    for frame in frames:
        if _is_library(frame.symbol) or _is_test_frame(frame) != tests:
            continue
        parsed = parse_symbol(frame.symbol) if frame.symbol else None
        if parsed is not None:
            names.extend(n for n in (parsed.class_name, parsed.method_name) if n)
    return list(dict.fromkeys(names))[:6]


def _category_queries(
    category: FailureCategory,
    facts: LogFacts,
    base: CodeFilters,
    max_length: int,
    top_k: int,
) -> list[tuple[str, RetrievalQuery]]:
    def make(text: str, label: str, **filters: object) -> tuple[str, RetrievalQuery]:
        query = RetrievalQuery(
            text=text or label,
            top_k=top_k,
            filters=base.model_copy(update=filters),
            purpose=f"category query: {label}"[:200],
        )
        return label, query

    if category is FailureCategory.MISSING_DEPENDENCY:
        artifact = _join([facts.missing_artifact, facts.missing_version], max_length)
        text = _join(["dependency", artifact, "pom.xml build.gradle"], max_length)
        return [make(text, "category:missing_dependency", chunk_kinds=("build",))]
    if category is FailureCategory.DOCKER_BUILD:
        text = _join([facts.docker_instruction, facts.docker_stage, "Dockerfile"], max_length)
        return [make(text, "category:docker_build", chunk_kinds=("container",))]
    if category is FailureCategory.CONFIG_ENV:
        key = facts.variable_name
        files = _join([key, "application.properties application.yml configuration"], max_length)
        classes = _join([key, "@Value @ConfigurationProperties configuration class"], max_length)
        return [
            make(files, "category:config_env:files", chunk_kinds=("config",)),
            make(classes, "category:config_env:classes", is_test=False),
        ]
    if category is FailureCategory.COMPILATION_BUILD:
        path = _compiler_path(facts)
        if path is None:
            return []
        text = _join([facts.message, path], max_length)
        return [make(text, "category:compilation_build", path_prefix=path)]
    return []


def plan_queries(
    facts: LogFacts,
    classification: FailureClassification,
    *,
    repository: RepositoryRef,
    commit_sha: str,
    config: CodeRetrievalConfig | None = None,
) -> RetrievalPlan:
    """Build the retrieval plan. Pure and deterministic.

    Args:
        facts: Facts extracted from the logs (untrusted text).
        classification: Provides the categories to target. An ambiguous outcome targets every
            candidate category. Unclassified and unsupported outcomes add no category queries.
        repository: Repository of the index snapshot.
        commit_sha: Commit of the index snapshot.
        config: Tuning values. Defaults to ``CodeRetrievalConfig()``.
    """
    cfg = config if config is not None else CodeRetrievalConfig()
    lookups = _plan_lookups(facts, repository, commit_sha, cfg)
    base = CodeFilters(repository=repository.full_name, commit_sha=commit_sha)
    frames = list(facts.stack_frames)
    shared = [
        _simple_exception(facts),
        facts.message,
        facts.variable_name,
        facts.missing_artifact,
    ]
    candidates: list[tuple[QueryKind, str, RetrievalQuery]] = []
    prod_text = _join([*shared, *_frame_names(frames, tests=False)], cfg.max_query_length)
    test_text = _join(
        [facts.failing_test, *shared, *_frame_names(frames, tests=True)], cfg.max_query_length
    )
    for text, label, is_test in (
        (prod_text, "semantic:production", False),
        (test_text, "semantic:test", True),
    ):
        if text:
            query = RetrievalQuery(
                text=text,
                top_k=cfg.top_k,
                filters=base.model_copy(update={"is_test": is_test}),
                purpose=f"{label} from log facts",
            )
            candidates.append(("semantic", label, query))
    categories = classification.categories
    for category in categories:
        for label, query in _category_queries(
            category, facts, base, cfg.max_query_length, cfg.top_k
        ):
            candidates.append(("category", label, query))
    queries: list[PlannedQuery] = []
    seen: set[str] = set()
    for kind, label, query in candidates:
        key = query.model_dump_json(exclude={"purpose"})
        if key in seen or len(queries) >= cfg.max_semantic_queries:
            continue
        seen.add(key)
        queries.append(PlannedQuery(query=query, kind=kind, label=label))
    return RetrievalPlan(
        repository=repository.full_name,
        commit_sha=commit_sha,
        lookups=lookups,
        queries=tuple(queries),
        categories=categories,
    )


# --------------------------------------------------------------------------------- execution
def _chunk_id(result: RetrievalResult) -> str:
    meta = result.metadata
    return meta.chunk_id if isinstance(meta, CodeResultMetadata) else result.result_id


def _drop_reason(
    result: RetrievalResult, repository: str, commit_sha: str
) -> Literal["not_code_reference", "wrong_snapshot", "inconsistent_metadata"] | None:
    ref = result.evidence_ref
    meta = result.metadata
    if not isinstance(ref, CodeRef) or not isinstance(meta, CodeResultMetadata):
        return "not_code_reference"
    if ref.repository != repository or ref.commit_sha != commit_sha:
        return "wrong_snapshot"
    if (
        meta.repository != repository
        or meta.commit_sha != commit_sha
        or meta.path != ref.path
        or (meta.start_line, meta.end_line) != (ref.start_line, ref.end_line)
    ):
        return "inconsistent_metadata"
    return None


def combine_status(*, has_results: bool, any_confident: bool, any_error: bool) -> RetrievalStatus:
    """Overall status. See the module docstring for the precedence."""
    if not has_results:
        return RetrievalStatus.ERROR if any_error else RetrievalStatus.NO_RELEVANT_RESULTS
    return RetrievalStatus.SUCCESS if any_confident else RetrievalStatus.LOW_CONFIDENCE


@dataclass(slots=True)
class _Collector:
    repository: str
    commit_sha: str
    best: dict[str, RetrievedCode]
    order: list[str]
    dropped: list[DroppedResult]
    confident: set[str]

    def add(self, response: RetrievalResponse, kind: QueryKind, label: str) -> int:
        """Add the usable results of one response. Returns how many chunks were accepted."""
        accepted = 0
        for result in response.results:
            chunk_id = _chunk_id(result)
            reason = _drop_reason(result, self.repository, self.commit_sha)
            ref = result.evidence_ref
            if reason is not None or not isinstance(ref, CodeRef):
                self.dropped.append(DroppedResult(chunk_id, reason or "not_code_reference", label))
                continue
            accepted += 1
            if response.status is RetrievalStatus.SUCCESS:
                self.confident.add(chunk_id)
            current = self.best.get(chunk_id)
            if current is None:
                self.best[chunk_id] = RetrievedCode(result, kind, label, result.relevance, ref)
                self.order.append(chunk_id)
            elif result.relevance > current.relevance:
                self.best[chunk_id] = RetrievedCode(
                    result, current.origin, current.label, result.relevance, ref
                )
        return accepted


def run_plan(plan: RetrievalPlan, retriever: Retriever, lookup: CodeLookup) -> RetrievalOutcome:
    """Run a plan: lookups first, then semantic queries, then category queries.

    Never raises for expected conditions. Failed calls become ``per_query`` and ``errors`` entries.
    Results are deduplicated by chunk ID, keeping the best relevance and the earliest origin.
    Results whose evidence reference is not a ``CodeRef`` of the queried repository and commit are
    dropped and listed in ``dropped``.

    Args:
        plan: The plan from :func:`plan_queries`.
        retriever: Semantic retriever.
        lookup: Exact lookup (often the same object as ``retriever``).
    """
    collector = _Collector(plan.repository, plan.commit_sha, {}, [], [], set())
    per_query: list[QueryOutcome] = []
    errors: list[RetrievalFailure] = []
    found_by_origin: dict[str, list[int | None]] = {}
    queries_by_origin: dict[str, list[CodeLookupQuery]] = {}

    def record(kind: QueryKind, label: str, response: RetrievalResponse) -> int | None:
        if response.status is RetrievalStatus.ERROR and response.error is not None:
            errors.append(RetrievalFailure(kind, label, response.error))
            per_query.append(QueryOutcome(kind, label, response.status, 0, response.error))
            return None
        count = collector.add(response, kind, label)
        per_query.append(QueryOutcome(kind, label, response.status, count))
        return count

    for planned in plan.lookups:
        label = lookup_label(planned.query)
        count = record("lookup", label, lookup.lookup(planned.query))
        for origin in (planned.origin, *planned.shared_origins):
            found_by_origin.setdefault(origin, []).append(count)
            queries_by_origin.setdefault(origin, []).append(planned.query)
    for planned_query in plan.queries:
        record(planned_query.kind, planned_query.label, retriever.retrieve(planned_query.query))

    retained = tuple(collector.best[i] for i in collector.order)
    evidence = tuple(
        EvidenceItem.create(
            reference=item.reference,
            content=item.result.content,
            registered_by=REGISTERED_BY,
            relevance=item.relevance,
        )
        for item in retained
    )
    not_found = tuple(
        NotFoundLookup(origin=origin, queries=tuple(queries_by_origin[origin]))
        for origin, counts in found_by_origin.items()
        if all(c == 0 for c in counts)
    )
    status = combine_status(
        has_results=bool(retained),
        any_confident=bool(collector.confident),
        any_error=bool(errors),
    )
    return RetrievalOutcome(
        results=retained,
        evidence=evidence,
        status=status,
        per_query=tuple(per_query),
        not_found_lookups=not_found,
        errors=tuple(errors),
        dropped=tuple(collector.dropped),
    )


def lookup_label(query: CodeLookupQuery) -> str:
    target = ".".join(p for p in (query.class_name, query.method_name) if p)
    return f"lookup:{target}" if target and not query.path else f"lookup:{query.path or target}"
