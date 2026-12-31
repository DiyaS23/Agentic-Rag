"""Tests for the GitHub archive source provider (task 9.2), with generated tar fixtures."""

from __future__ import annotations

import gzip
import io
import tarfile
from pathlib import Path

import pytest

from buildsage.code_rag.sources import GitHubArchiveSourceProvider
from buildsage.common.errors import GitHubTimeoutError, NotFoundError, SourceProviderError
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import SourceProvider
from buildsage.contracts.testing.fake_github import FakeGitHubClient

REPO = RepositoryRef.parse("acme/orders")
SHA = "0123456789abcdef0123456789abcdef01234567"
TOP = f"acme-orders-{SHA[:7]}"


def build(
    entries: list[tuple[str, bytes | str | None]] | None = None,
    *,
    comment: str | None = SHA,
    extra: list[tarfile.TarInfo] | None = None,
) -> bytes:
    """Build a gzip tarball. ``entries`` are (name, content) with ``None`` meaning a directory."""
    raw = io.BytesIO()
    fmt = tarfile.PAX_FORMAT
    with tarfile.open(fileobj=raw, mode="w", format=fmt, pax_headers=_pax(comment)) as tar:
        for name, content in entries if entries is not None else [(f"{TOP}/A.java", b"class A {}")]:
            info = tarfile.TarInfo(name)
            if content is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                data = content.encode() if isinstance(content, str) else content
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        for info in extra or []:
            tar.addfile(info)
    return gzip.compress(raw.getvalue())


def _pax(comment: str | None) -> dict[str, str]:
    return {"comment": comment} if comment else {}


def link(name: str, target: str, *, hard: bool = False) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = tarfile.LNKTYPE if hard else tarfile.SYMTYPE
    info.linkname = target
    return info


def provider(
    tmp_path: Path, archive: bytes | Exception | None, **kwargs: int
) -> tuple[GitHubArchiveSourceProvider, FakeGitHubClient]:
    value = {} if archive is None else {(REPO.full_name, SHA): archive}
    client = FakeGitHubClient(archives=value)  # type: ignore[arg-type]
    return GitHubArchiveSourceProvider(client, cache_dir=tmp_path / "cache", **kwargs), client


def cache_entries(tmp_path: Path) -> list[Path]:
    cache = tmp_path / "cache"
    return sorted(cache.rglob("*")) if cache.exists() else []


def test_extracts_strips_prefix_and_records_identity(tmp_path: Path) -> None:
    archive = build(
        [
            (f"{TOP}/", None),
            (f"{TOP}/src/", None),
            (f"{TOP}/src/A.java", "class A {}"),
            (f"{TOP}/README.md", b"hi"),
        ]
    )
    prov, _ = provider(tmp_path, archive)
    source = prov.fetch(REPO, SHA)
    assert isinstance(source, SourceProvider)
    assert (source.repository, source.commit_sha) == (REPO, SHA)
    assert [f.path for f in source.list_files()] == ["README.md", "src/A.java"]
    assert source.read_file("src/A.java") == b"class A {}"
    assert (tmp_path / "cache" / "acme" / "orders" / SHA / "README.md").is_file()


def test_second_fetch_uses_the_cache(tmp_path: Path) -> None:
    prov, client = provider(tmp_path, build())
    prov.fetch(REPO, SHA)
    prov.fetch(REPO, SHA)
    assert len(client.archive_requests) == 1


@pytest.mark.parametrize(
    "name",
    [f"{TOP}/../evil", "/etc/passwd", "C:/x", f"{TOP}/a/../../b", f"{TOP}/a\\b", f"{TOP}//a"],
)
def test_unsafe_paths_reject_the_archive(tmp_path: Path, name: str) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/ok.txt", b"ok"), (name, b"x")]))
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_unsafe"
    assert not (tmp_path / "evil").exists()
    assert cache_entries(tmp_path) == [
        tmp_path / "cache" / "acme",
        tmp_path / "cache" / "acme" / "orders",
    ]


def test_symlinks_and_hardlinks_are_skipped(tmp_path: Path) -> None:
    archive = build(
        [(f"{TOP}/A.java", b"a")],
        extra=[
            link(f"{TOP}/sym", "/etc/passwd"),
            link(f"{TOP}/hard", f"{TOP}/A.java", hard=True),
            link(f"{TOP}/dir", ".."),
        ],
    )
    prov, _ = provider(tmp_path, archive)
    source = prov.fetch(REPO, SHA)
    assert [f.path for f in source.list_files()] == ["A.java"]
    root = tmp_path / "cache" / "acme" / "orders" / SHA
    assert not any(p.is_symlink() for p in root.rglob("*"))
    assert sorted(p.name for p in root.iterdir()) == ["A.java"]


def test_file_through_a_skipped_symlink_stays_inside(tmp_path: Path) -> None:
    archive = build(
        [(f"{TOP}/d/file.txt", b"x"), (f"{TOP}/ok", b"y")],
        extra=[link(f"{TOP}/d", "/tmp")],  # noqa: S108
    )
    prov, _ = provider(tmp_path, archive)
    source = prov.fetch(REPO, SHA)
    assert [f.path for f in source.list_files()] == ["d/file.txt", "ok"]


@pytest.mark.parametrize("kind", [tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE])
def test_special_files_reject_the_archive(tmp_path: Path, kind: bytes) -> None:
    info = tarfile.TarInfo(f"{TOP}/dev")
    info.type = kind
    prov, _ = provider(tmp_path, build(extra=[info]))
    with pytest.raises(SourceProviderError, match="unsupported"):
        prov.fetch(REPO, SHA)
    assert not (tmp_path / "cache" / "acme" / "orders" / SHA).exists()


def test_download_over_limit_is_rejected(tmp_path: Path) -> None:
    archive = build()
    prov, _ = provider(tmp_path, archive, max_archive_bytes=len(archive) - 1)
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_too_large"


def test_download_at_limit_is_accepted(tmp_path: Path) -> None:
    archive = build()
    prov, _ = provider(tmp_path, archive, max_archive_bytes=len(archive))
    assert prov.fetch(REPO, SHA).list_files()


def test_oversized_file_is_skipped_not_written(tmp_path: Path) -> None:
    archive = build([(f"{TOP}/big.bin", b"x" * 50), (f"{TOP}/small.txt", b"s")])
    prov, _ = provider(tmp_path, archive, max_file_bytes=10)
    assert [f.path for f in prov.fetch(REPO, SHA).list_files()] == ["small.txt"]


def test_total_size_over_limit_rejects(tmp_path: Path) -> None:
    archive = build([(f"{TOP}/a", b"x" * 30), (f"{TOP}/b", b"x" * 30)])
    prov, _ = provider(tmp_path, archive, max_total_bytes=50)
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_too_large"
    assert not (tmp_path / "cache" / "acme" / "orders" / SHA).exists()


def test_too_many_entries_reject(tmp_path: Path) -> None:
    archive = build([(f"{TOP}/f{n}", b"x") for n in range(6)])
    prov, _ = provider(tmp_path, archive, max_files=5)
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_too_many_files"


@pytest.mark.parametrize(
    "data", [b"", b"not a tarball at all", gzip.compress(b"plain text, not tar" * 50)]
)
def test_invalid_data_is_rejected(tmp_path: Path, data: bytes) -> None:
    prov, _ = provider(tmp_path, data)
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code in {"source.archive_invalid", "source.archive_empty"}


def test_truncated_gzip_is_rejected_and_leaves_nothing(tmp_path: Path) -> None:
    archive = build([(f"{TOP}/a", b"x" * 100_000 + bytes(range(256)) * 200)])
    prov, _ = provider(tmp_path, archive[: len(archive) // 2])
    with pytest.raises(SourceProviderError):
        prov.fetch(REPO, SHA)
    cache = tmp_path / "cache" / "acme" / "orders"
    assert list(cache.iterdir()) == []


def test_empty_archive_is_rejected(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/", None)]))
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_empty"


def test_multiple_top_level_entries_are_rejected(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/a", b"x"), ("other/b", b"y")]))
    with pytest.raises(SourceProviderError, match="top-level"):
        prov.fetch(REPO, SHA)


def test_top_level_file_is_rejected(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build([("loose.txt", b"x")]))
    with pytest.raises(SourceProviderError, match="top-level"):
        prov.fetch(REPO, SHA)


def test_duplicate_path_is_rejected(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/a", b"x"), (f"{TOP}/a", b"y")]))
    with pytest.raises(SourceProviderError, match="duplicate"):
        prov.fetch(REPO, SHA)
    assert not (tmp_path / "cache" / "acme" / "orders" / SHA).exists()


@pytest.mark.parametrize("sha", ["abc1234", SHA.upper(), SHA[:-1], SHA + "0", "../" + SHA[3:], ""])
def test_invalid_sha_is_rejected_without_a_request(tmp_path: Path, sha: str) -> None:
    prov, client = provider(tmp_path, build())
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, sha)
    assert info.value.code == "source.invalid_commit"
    assert client.archive_requests == []


def test_archive_for_a_different_commit_is_rejected(tmp_path: Path) -> None:
    other = "f" * 40
    prov, _ = provider(tmp_path, build(comment=other))
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_mismatch"
    assert not (tmp_path / "cache" / "acme" / "orders" / SHA).exists()


def test_without_pax_comment_the_directory_suffix_is_checked(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build(comment=None))
    assert prov.fetch(REPO, SHA).list_files()
    wrong = build([("acme-orders-fffffff/A.java", b"x")], comment=None)
    prov2, _ = provider(tmp_path / "two", wrong)
    with pytest.raises(SourceProviderError, match="different commit"):
        prov2.fetch(REPO, SHA)


def test_wrong_repository_has_no_archive(tmp_path: Path) -> None:
    prov, client = provider(tmp_path, build())
    with pytest.raises(NotFoundError):
        prov.fetch(RepositoryRef.parse("acme/other"), SHA)
    assert client.archive_requests == [("acme/other", SHA)]


def test_github_errors_propagate_typed_and_leave_no_cache(tmp_path: Path) -> None:
    client = FakeGitHubClient(errors={"download_repository_archive": GitHubTimeoutError("slow")})
    prov = GitHubArchiveSourceProvider(client, cache_dir=tmp_path / "cache")
    with pytest.raises(GitHubTimeoutError):
        prov.fetch(REPO, SHA)
    assert cache_entries(tmp_path) == []


def test_extracted_secret_files_stay_unreadable(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/.env", b"TOKEN=x"), (f"{TOP}/a", b"a")]))
    source = prov.fetch(REPO, SHA)
    with pytest.raises(SourceProviderError):
        source.read_file(".env")


def test_bad_limits_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceProviderError):
        GitHubArchiveSourceProvider(FakeGitHubClient(), cache_dir=tmp_path, max_files=0)
