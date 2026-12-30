"""Tests for the file filter (task 9.3)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from buildsage.code_rag.filtering import (
    SKIP_REASONS,
    FileFilter,
    FileFilterConfig,
)
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.common.errors import SourceProviderError
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import SourceFileInfo

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"
SHA = "abc1234"
REPO = RepositoryRef.parse("acme/orders")


def source(root: Path) -> LocalDirectorySource:
    return LocalDirectorySource(REPO, SHA, root)


def write(root: Path, rel: str, data: bytes | str = b"x") -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data.encode() if isinstance(data, str) else data)


def skipped_map(root: Path, config: FileFilterConfig | None = None) -> dict[str, str]:
    result = FileFilter(config).filter(source(root))
    return {s.path: s.reason for s in result.skipped}


def test_java_app_included_with_kinds() -> None:
    result = FileFilter().filter(source(APP))
    kinds = {f.path: f.file_kind for f in result.included}
    assert kinds["pom.xml"] == "build"
    assert kinds["Dockerfile"] == "container"
    assert kinds["src/main/resources/application.properties"] == "config"
    assert kinds[".github/workflows/ci.yml"] == "workflow"
    assert kinds[".dockerignore"] == "container"
    java = [p for p, k in kinds.items() if k == "java"]
    assert java
    assert all(p.endswith(".java") for p in java)
    assert not result.skipped
    pom = next(f for f in result.included if f.path == "pom.xml")
    assert pom.content == (APP / "pom.xml").read_bytes()
    assert pom.size_bytes == len(pom.content)


def test_every_file_is_reported(tmp_path: Path) -> None:
    write(tmp_path, "A.java")
    write(tmp_path, "logo.png")
    write(tmp_path, "build/skip.txt")
    result = FileFilter().filter(source(tmp_path))
    listed = {f.path for f in source(tmp_path).list_files()}
    assert {f.path for f in result.included} | {s.path for s in result.skipped} == listed
    assert {s.reason for s in result.skipped} <= set(SKIP_REASONS)


def test_binary_file_skipped(tmp_path: Path) -> None:
    write(tmp_path, "Bin.java", b"class A {}\x00\x01")
    write(tmp_path, "Late.java", b"a" * 9000 + b"\x00")
    result = FileFilter().filter(source(tmp_path))
    assert {s.path: s.reason for s in result.skipped} == {"Bin.java": "binary"}
    assert [f.path for f in result.included] == ["Late.java"]


def test_oversized_file_skipped(tmp_path: Path) -> None:
    write(tmp_path, "Big.java", b"a" * 2000)
    write(tmp_path, "Small.java", b"a" * 10)
    config = FileFilterConfig.default(max_file_bytes=1000)
    assert skipped_map(tmp_path, config) == {"Big.java": "too_large"}


def test_env_files_are_secret_but_example_is_included(tmp_path: Path) -> None:
    write(tmp_path, ".env", "TOKEN=abc")
    write(tmp_path, ".env.local", "TOKEN=abc")
    write(tmp_path, "sub/.env.production", "TOKEN=abc")
    write(tmp_path, ".env.example", "TOKEN=")
    result = FileFilter().filter(source(tmp_path))
    assert {s.path: s.reason for s in result.skipped} == {
        ".env": "secret_file",
        ".env.local": "secret_file",
        "sub/.env.production": "secret_file",
    }
    assert [(f.path, f.file_kind) for f in result.included] == [(".env.example", "config")]


@pytest.mark.parametrize("name", ["logo.png", "A.class", "app.jar", "README.md"])
def test_excluded_extension(tmp_path: Path, name: str) -> None:
    write(tmp_path, name)
    assert skipped_map(tmp_path) == {name: "not_included"}


def test_kind_rules(tmp_path: Path) -> None:
    names = {
        "build.gradle.kts": "build",
        "settings.gradle": "build",
        "gradle.properties": "build",
        "Dockerfile.dev": "container",
        "app.dockerfile": "container",
        "docker-compose.yaml": "container",
        "conf/app.yml": "config",
        ".github/workflows/x.yaml": "workflow",
        "other/workflows/x.yml": "config",
    }
    for name in names:
        write(tmp_path, name)
    result = FileFilter().filter(source(tmp_path))
    assert {f.path: f.file_kind for f in result.included} == names


class _Stub:
    repository = REPO
    commit_sha = SHA

    def list_files(self) -> tuple[SourceFileInfo, ...]:
        return (
            SourceFileInfo(path="B.java", size_bytes=1),
            SourceFileInfo(path="A.java", size_bytes=1),
            SourceFileInfo(path="Boom.java", size_bytes=1),
        )

    def read_file(self, path: str) -> bytes:
        if path == "A.java":
            raise SourceProviderError("nope")
        if path == "Boom.java":
            raise RuntimeError("unexpected")
        return b"ok"


def test_unreadable_skipped_and_other_errors_propagate() -> None:
    class Partial(_Stub):
        def list_files(self) -> tuple[SourceFileInfo, ...]:
            return tuple(i for i in super().list_files() if i.path != "Boom.java")

    result = FileFilter().filter(Partial())
    assert [f.path for f in result.included] == ["B.java"]
    assert [(s.path, s.reason) for s in result.skipped] == [("A.java", "unreadable")]
    with pytest.raises(RuntimeError):
        FileFilter().filter(_Stub())


def test_custom_config(tmp_path: Path) -> None:
    write(tmp_path, "main.kt")
    write(tmp_path, "A.java")
    write(tmp_path, "gen/B.java")
    config = replace(
        FileFilterConfig.default(),
        include_extensions=((".kt", "java"),),
        include_names=(),
        include_globs=(),
        exclude_globs=("gen/*",),
    )
    result = FileFilter(config).filter(source(tmp_path))
    assert [f.path for f in result.included] == ["main.kt"]
    assert skipped_map(tmp_path, config) == {"A.java": "not_included", "gen/B.java": "not_included"}


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        FileFilterConfig.default(max_file_bytes=0)
    with pytest.raises(ValueError, match="Unknown file kind"):
        FileFilterConfig((("x", "bogus"),), (), (), (), 10)  # type: ignore[arg-type]


def test_deterministic_and_sorted() -> None:
    first = FileFilter().filter(source(APP))
    second = FileFilter().filter(source(APP))
    assert first == second
    paths = [f.path for f in first.included]
    assert paths == sorted(paths)
