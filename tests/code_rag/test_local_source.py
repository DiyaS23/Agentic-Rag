"""Tests for the local directory source provider (task 9.1)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.common.errors import SourceProviderError
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import SourceProvider

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"
SHA = "abc1234"
REPO = RepositoryRef.parse("acme/orders")


def make(root: Path, **kwargs: object) -> LocalDirectorySource:
    return LocalDirectorySource(REPO, SHA, root, **kwargs)  # type: ignore[arg-type]


def test_lists_java_app_sorted_with_sizes() -> None:
    provider = make(APP)
    files = provider.list_files()
    paths = [f.path for f in files]
    assert paths == sorted(paths)
    assert all("\\" not in p and not p.startswith("/") for p in paths)
    order = [f for f in files if f.path.endswith("/OrderService.java")]
    assert len(order) == 1
    assert order[0].size_bytes == (APP / order[0].path).stat().st_size
    assert provider.read_file(order[0].path) == (APP / order[0].path).read_bytes()


def test_satisfies_protocol() -> None:
    provider = make(APP)
    assert isinstance(provider, SourceProvider)
    assert provider.repository == REPO
    assert provider.commit_sha == SHA


@pytest.mark.parametrize(
    "bad", ["../x", "a/../../x", "/etc/passwd", "a\\b", "a\x00b", "", "a//b", "C:/x"]
)
def test_rejects_unsafe_paths(bad: str) -> None:
    with pytest.raises(SourceProviderError):
        make(APP).read_file(bad)


def test_symlinks_skipped_and_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "ok.txt").write_text("ok")
    (root / "sub").mkdir()
    (root / "sub" / "real.txt").write_text("r")
    try:
        (root / "link.txt").symlink_to(outside)
        (root / "dirlink").symlink_to(root / "sub", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported")
    provider = make(root)
    assert [f.path for f in provider.list_files()] == ["ok.txt", "sub/real.txt"]
    with pytest.raises(SourceProviderError) as info:
        provider.read_file("link.txt")
    assert str(tmp_path) not in str(info.value)
    with pytest.raises(SourceProviderError):
        provider.read_file("dirlink/real.txt")


def test_skips_tool_directories(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x")
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "A.class").write_text("x")
    (tmp_path / "a.txt").write_text("a")
    assert [f.path for f in make(tmp_path).list_files()] == ["a.txt"]
    custom = make(tmp_path, skip_dirs={"target"})
    assert [f.path for f in custom.list_files()] == [".git/config", "a.txt"]


def test_oversized_and_missing_files(tmp_path: Path) -> None:
    (tmp_path / "big.bin").write_bytes(b"x" * 20)
    provider = make(tmp_path, max_file_bytes=10)
    with pytest.raises(SourceProviderError):
        provider.read_file("big.bin")
    with pytest.raises(SourceProviderError):
        provider.read_file("missing.txt")


def test_bad_root_and_bad_sha(tmp_path: Path) -> None:
    with pytest.raises(SourceProviderError):
        make(tmp_path / "nope")
    (tmp_path / "f").write_text("x")
    with pytest.raises(SourceProviderError):
        make(tmp_path / "f")
    for sha in ("XYZ", "abc", "ABCDEF1", ""):
        with pytest.raises(SourceProviderError):
            LocalDirectorySource(REPO, sha, tmp_path)


def test_patched_copy_variant(tmp_path: Path) -> None:
    variant = tmp_path / "variant"
    shutil.copytree(APP, variant)
    target = next(p for p in variant.rglob("OrderService.java"))
    rel = target.relative_to(variant).as_posix()
    target.write_bytes(b"// patched\r\n")
    provider = make(variant)
    assert provider.read_file(rel) == b"// patched\r\n"
    entry = next(f for f in provider.list_files() if f.path == rel)
    assert entry.size_bytes == len(b"// patched\r\n")


@pytest.mark.parametrize("name", [".env", ".env.local", ".env.production", "sub/.env"])
def test_read_file_refuses_secret_files(tmp_path: Path, name: str) -> None:
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("TOKEN=hunter2")
    with pytest.raises(SourceProviderError) as info:
        make(tmp_path).read_file(name)
    assert "hunter2" not in str(info.value)
    assert str(tmp_path) not in str(info.value)


def test_read_file_allows_env_example(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("TOKEN=")
    assert make(tmp_path).read_file(".env.example") == b"TOKEN="


def test_list_files_still_lists_secret_files(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("TOKEN=x")
    assert [f.path for f in make(tmp_path).list_files()] == [".env"]


def test_read_file_refuses_skip_dirs(tmp_path: Path) -> None:
    for rel in (".git/config", "node_modules/pkg/index.js"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
        with pytest.raises(SourceProviderError):
            make(tmp_path).read_file(rel)
    # A custom skip-dir set replaces the default one.
    assert make(tmp_path, skip_dirs={"target"}).read_file(".git/config") == b"x"


def test_custom_secret_rule(tmp_path: Path) -> None:
    (tmp_path / "creds.json").write_text("{}")
    (tmp_path / ".env").write_text("A=1")
    provider = make(tmp_path, secret_globs=("creds.*",), secret_exceptions=())
    with pytest.raises(SourceProviderError):
        provider.read_file("creds.json")
    assert provider.read_file(".env") == b"A=1"


def test_fifo_is_refused_without_blocking(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("mkfifo unavailable")
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(SourceProviderError):
        make(tmp_path).read_file("pipe")


def test_final_symlink_refused_by_nofollow(tmp_path: Path) -> None:
    if not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("O_NOFOLLOW unavailable")
    (tmp_path / "real.txt").write_text("r")
    try:
        (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported")
    provider = make(tmp_path)
    # Defeat the component-wise symlink check to prove the open itself refuses.
    with pytest.raises(SourceProviderError):
        provider._read_checked(tmp_path / "link.txt", "link.txt")
