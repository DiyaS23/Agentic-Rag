"""Tests for the GitHub archive source provider (task 9.2), with generated tar fixtures."""

from __future__ import annotations

import errno
import gzip
import io
import json
import os
import tarfile
import time
import tracemalloc
import unicodedata
from pathlib import Path

import pytest

from buildsage.code_rag.sources import GitHubArchiveSourceProvider
from buildsage.code_rag.sources import github_archive as ga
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


# ------------------------------------------------------------------ hardening (task 9.2 fixes)
SNAPSHOT = Path("acme") / "orders" / SHA


def snapshot_dir(tmp_path: Path) -> Path:
    return tmp_path / "cache" / SNAPSHOT


def marker_file(tmp_path: Path) -> Path:
    return snapshot_dir(tmp_path).with_name(SHA + ".snapshot.json")


def metadata_bomb(kind: bytes, declared: int) -> bytes:
    """A small gzip whose first record declares ``declared`` bytes of PAX or GNU metadata."""
    info = tarfile.TarInfo("bomb")
    info.type = kind
    info.size = declared
    fmt = tarfile.PAX_FORMAT if kind == tarfile.XHDTYPE else tarfile.GNU_FORMAT
    header = info.tobuf(fmt, "utf-8", "surrogateescape")[:512]
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb") as gz:
        gz.write(header)
        zeros = bytes(1 << 20)
        for _ in range(declared >> 20):
            gz.write(zeros)
    return out.getvalue()


@pytest.mark.parametrize("kind", [tarfile.XHDTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.XGLTYPE])
def test_oversized_metadata_record_is_rejected_with_bounded_memory(
    tmp_path: Path, kind: bytes
) -> None:
    archive = metadata_bomb(kind, 300 * (1 << 20))
    assert len(archive) < 2_000_000
    prov, _ = provider(tmp_path, archive)
    tracemalloc.start()
    try:
        with pytest.raises(SourceProviderError) as info:
            prov.fetch(REPO, SHA)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert info.value.code == "source.archive_too_large"
    assert peak < 20 * (1 << 20)
    assert not snapshot_dir(tmp_path).exists()
    assert not marker_file(tmp_path).exists()


def test_reader_refuses_oversized_reads_even_without_the_metadata_hooks() -> None:
    raw = io.BytesIO(gzip.compress(bytes(4096)))
    reader = ga._CappedGzipReader(raw, max_bytes=10_000)
    with pytest.raises(SourceProviderError) as info:
        reader.read(ga._MAX_READ_BYTES + 1)
    assert info.value.code == "source.archive_too_large"
    assert len(reader.read(512)) == 512
    assert reader.tell() == 512
    with pytest.raises(SourceProviderError):
        reader.seek(0)  # backwards


def test_reader_stops_at_the_decompressed_cap() -> None:
    reader = ga._CappedGzipReader(io.BytesIO(gzip.compress(bytes(100_000))), max_bytes=5000)
    with pytest.raises(SourceProviderError) as info:
        reader.seek(50_000)
    assert info.value.code == "source.archive_too_large"


def test_too_many_metadata_records_are_rejected(tmp_path: Path) -> None:
    long_dir = "d" * 120  # names over 100 characters force one PAX record per entry
    names = [f"{TOP}/node_modules/{long_dir}{n}" for n in range(ga._MIN_METADATA_RECORDS + 50)]
    prov, _ = provider(
        tmp_path, build([(n, b"") for n in names] + [(f"{TOP}/ok", b"1")]), max_files=5
    )
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_too_large"
    assert "metadata" in str(info.value)


def test_gzip_bomb_in_skipped_content_stops_at_the_decompressed_cap(tmp_path: Path) -> None:
    bomb = bytes(20 * (1 << 20))
    prov, _ = provider(
        tmp_path,
        build([(f"{TOP}/ok", b"1"), (f"{TOP}/node_modules/big.bin", bomb)]),
        max_total_bytes=1000,
        max_files=5,
    )
    tracemalloc.start()
    try:
        with pytest.raises(SourceProviderError) as info:
            prov.fetch(REPO, SHA)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert info.value.code == "source.archive_too_large"
    assert "decompressed" in str(info.value)
    assert peak < 20 * (1 << 20)
    assert not snapshot_dir(tmp_path).exists()


def test_gzip_bomb_in_a_regular_file_is_rejected_before_it_is_written(tmp_path: Path) -> None:
    prov, _ = provider(
        tmp_path, build([(f"{TOP}/zeros", bytes(5 * (1 << 20)))]), max_total_bytes=1000
    )
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_too_large"
    assert list((tmp_path / "cache" / "acme" / "orders").iterdir()) == []


def test_sparse_entries_are_rejected(tmp_path: Path) -> None:
    info = tarfile.TarInfo(f"{TOP}/sparse")
    info.type = tarfile.GNUTYPE_SPARSE
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as tar:
        tar.addfile(info)
    prov, _ = provider(tmp_path, gzip.compress(raw.getvalue()))
    with pytest.raises(SourceProviderError, match="unsupported"):
        prov.fetch(REPO, SHA)


def test_garbage_and_truncated_headers_are_invalid(tmp_path: Path) -> None:
    good = gzip.decompress(build([(f"{TOP}/a", b"x" * 1000)]))
    cases = {
        "garbage": gzip.compress(b"A" * 1024),
        "cut_header": gzip.compress(good[:300]),
        "cut_data": gzip.compress(good[:700]),
        "bad_checksum": gzip.compress(good[:148] + b"zzzzzzzz" + good[156:]),
    }
    for name, data in cases.items():
        prov, _ = provider(tmp_path / name, data)
        with pytest.raises(SourceProviderError) as info:
            prov.fetch(REPO, SHA)
        assert info.value.code == "source.archive_invalid", name
        assert list((tmp_path / name / "cache" / "acme" / "orders").iterdir()) == [], name


# ---- case and Unicode collisions
@pytest.mark.parametrize(
    "entries",
    [
        [("A.java", b"1"), ("a.java", b"2")],
        [("A/x.java", b"1"), ("a/y.java", b"2")],
        [("src/", None), ("SRC/y.java", b"2")],
        [("dir/x", b"1"), ("DIR", b"2")],
        [(unicodedata.normalize("NFC", "caf\u00e9.java"), b"1"), ("cafe\u0301.java", b"2")],
    ],
)
def test_case_and_unicode_collisions_reject_the_archive(
    tmp_path: Path, entries: list[tuple[str, bytes | None]]
) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/{n}", c) for n, c in entries]))
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_case_collision"
    assert list((tmp_path / "cache" / "acme" / "orders").iterdir()) == []


def test_same_directory_named_implicitly_and_explicitly_is_not_a_collision(
    tmp_path: Path,
) -> None:
    prov, _ = provider(
        tmp_path, build([(f"{TOP}/a/x", b"1"), (f"{TOP}/a/", None), (f"{TOP}/a/y", b"2")])
    )
    assert [f.path for f in prov.fetch(REPO, SHA).list_files()] == ["a/x", "a/y"]


# ---- cache marker and completeness
def test_marker_is_a_sibling_and_never_listed(tmp_path: Path) -> None:
    prov, client = provider(tmp_path, build())
    source = prov.fetch(REPO, SHA)
    meta = json.loads(marker_file(tmp_path).read_text())
    assert meta["repository"] == "acme/orders"
    assert meta["commit_sha"] == SHA
    assert meta["file_count"] == 1
    assert meta["format"] == 1
    assert [f.path for f in source.list_files()] == ["A.java"]
    prov.fetch(REPO, SHA)
    assert len(client.archive_requests) == 1


def test_directory_without_a_marker_is_removed_and_fetched_again(tmp_path: Path) -> None:
    snap = snapshot_dir(tmp_path)
    snap.mkdir(parents=True)
    (snap / "stale.java").write_text("partial")
    prov, client = provider(tmp_path, build())
    assert [f.path for f in prov.fetch(REPO, SHA).list_files()] == ["A.java"]
    assert len(client.archive_requests) == 1
    assert not (snap / "stale.java").exists()


def test_empty_directory_with_a_marker_is_not_a_cache(tmp_path: Path) -> None:
    prov, client = provider(tmp_path, build())
    prov.fetch(REPO, SHA)
    (snapshot_dir(tmp_path) / "A.java").unlink()
    assert [f.path for f in prov.fetch(REPO, SHA).list_files()] == ["A.java"]
    assert len(client.archive_requests) == 2


@pytest.mark.parametrize(
    "change", [{"repository": "acme/other"}, {"commit_sha": "f" * 40}, {"format": 99}]
)
def test_marker_for_another_snapshot_is_not_a_cache(
    tmp_path: Path, change: dict[str, object]
) -> None:
    prov, client = provider(tmp_path, build())
    prov.fetch(REPO, SHA)
    meta = json.loads(marker_file(tmp_path).read_text())
    meta.update(change)
    marker_file(tmp_path).write_text(json.dumps(meta))
    prov.fetch(REPO, SHA)
    assert len(client.archive_requests) == 2
    assert json.loads(marker_file(tmp_path).read_text())["repository"] == "acme/orders"


def test_corrupt_marker_is_not_a_cache(tmp_path: Path) -> None:
    prov, client = provider(tmp_path, build())
    prov.fetch(REPO, SHA)
    marker_file(tmp_path).write_text("{not json")
    prov.fetch(REPO, SHA)
    assert len(client.archive_requests) == 2


def test_symlink_in_place_of_the_snapshot_is_removed_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    snap = snapshot_dir(tmp_path)
    snap.parent.mkdir(parents=True)
    snap.symlink_to(outside, target_is_directory=True)
    prov, _ = provider(tmp_path, build())
    prov.fetch(REPO, SHA)
    assert (outside / "keep.txt").read_text() == "keep"
    assert not snap.is_symlink()
    assert (snap / "A.java").is_file()


def test_symlinked_repository_directory_in_the_cache_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "cache" / "acme").mkdir(parents=True)
    (tmp_path / "cache" / "acme" / "orders").symlink_to(outside, target_is_directory=True)
    prov, _ = provider(tmp_path, build())
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.cache_unsafe"
    assert list(outside.iterdir()) == []


def test_failed_extraction_leaves_no_snapshot_marker_or_temp_files(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/ok.txt", b"ok"), (f"{TOP}/a/../b", b"x")]))
    with pytest.raises(SourceProviderError):
        prov.fetch(REPO, SHA)
    assert list((tmp_path / "cache" / "acme" / "orders").iterdir()) == []


def test_failure_after_extraction_leaves_no_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object) -> None:
        raise OSError(errno.EIO, "boom")

    monkeypatch.setattr(ga.os, "rename", boom)
    prov, _ = provider(tmp_path, build())
    with pytest.raises(SourceProviderError, match="install"):
        prov.fetch(REPO, SHA)
    assert list((tmp_path / "cache" / "acme" / "orders").iterdir()) == []


# ---- stale staging sweep
def test_stale_staging_entries_are_removed_and_fresh_ones_kept(tmp_path: Path) -> None:
    parent = tmp_path / "cache" / "acme" / "orders"
    parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    old, fresh, other = parent / ".tmp-old", parent / ".tmp-fresh", parent / "unrelated"
    for d in (old, fresh, other):
        d.mkdir()
        (d / "f").write_text("x")
    link = parent / ".tmp-link"
    link.symlink_to(outside, target_is_directory=True)
    archive = parent / ".tmp-archive-old.tgz"
    archive.write_bytes(b"x")
    past = time.time() - 7200
    for path in (old, archive, other):
        os.utime(path, (past, past))
    os.utime(link, (past, past), follow_symlinks=False)
    prov, _ = provider(tmp_path, build())
    prov.fetch(REPO, SHA)
    assert not old.exists()
    assert not archive.exists()
    assert not os.path.lexists(link)
    assert (outside / "keep.txt").read_text() == "keep"
    assert (fresh / "f").is_file()
    assert (other / "f").is_file()  # not a staging name, never touched


# ---- skipped content
def test_skipped_directories_secrets_and_large_files_are_not_extracted(tmp_path: Path) -> None:
    archive = build(
        [
            (f"{TOP}/src/A.java", b"class A {}"),
            (f"{TOP}/.env", b"TOKEN=x"),
            (f"{TOP}/conf/.env.prod", b"TOKEN=y"),
            (f"{TOP}/.env.example", b"TOKEN="),
            (f"{TOP}/.git/config", b"[core]"),
            (f"{TOP}/.git/HEAD", b"ref"),
            (f"{TOP}/web/node_modules/lib/index.js", b"x" * 500),
            (f"{TOP}/web/node_modules/lib/b.js", b"x" * 500),
            (f"{TOP}/huge.bin", b"x" * 50),
        ],
        extra=[link(f"{TOP}/node_modules/.bin", "x")],
    )
    # 3 kept files, far fewer bytes than the skipped content: none of it may count.
    prov, _ = provider(tmp_path, archive, max_files=3, max_total_bytes=200, max_file_bytes=40)
    source = prov.fetch(REPO, SHA)
    root = snapshot_dir(tmp_path)
    assert sorted(f.path for f in source.list_files()) == [".env.example", "src/A.java"]
    assert not (root / ".env").exists()
    assert not (root / ".git").exists()
    assert not (root / "web").exists()
    skipped = {(s.path, s.reason) for s in prov.skipped_files(REPO, SHA)}
    assert skipped == {
        (".env", "secret_file"),
        ("conf/.env.prod", "secret_file"),
        (".git/", "skipped_dir"),
        ("web/node_modules/", "skipped_dir"),
        ("node_modules/", "skipped_dir"),  # from the symlink entry node_modules/.bin
        ("huge.bin", "too_large"),
    }
    assert json.loads(marker_file(tmp_path).read_text())["skipped_total"] == 6


def test_skipped_files_of_an_uncached_snapshot_is_an_error(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build())
    with pytest.raises(SourceProviderError) as info:
        prov.skipped_files(REPO, SHA)
    assert info.value.code == "source.not_cached"


def test_skipped_list_is_available_after_a_cache_hit(tmp_path: Path) -> None:
    prov, client = provider(tmp_path, build([(f"{TOP}/a", b"1"), (f"{TOP}/.env", b"x")]))
    prov.fetch(REPO, SHA)
    fresh = GitHubArchiveSourceProvider(client, cache_dir=tmp_path / "cache")
    fresh.fetch(REPO, SHA)
    assert len(client.archive_requests) == 1
    assert [(s.path, s.reason) for s in fresh.skipped_files(REPO, SHA)] == [(".env", "secret_file")]


def test_special_entries_inside_skipped_directories_still_reject(tmp_path: Path) -> None:
    info = tarfile.TarInfo(f"{TOP}/node_modules/dev")
    info.type = tarfile.CHRTYPE
    prov, _ = provider(tmp_path, build(extra=[info]))
    with pytest.raises(SourceProviderError, match="unsupported"):
        prov.fetch(REPO, SHA)


# ---- OS errors
def test_overlong_path_component_is_reported_as_an_unsafe_archive(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build([(f"{TOP}/{'a' * 300}.java", b"x")]))
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.archive_unsafe"
    assert "too long" in str(info.value)


@pytest.mark.parametrize(
    ("number", "code"),
    [
        (errno.ENOSPC, "source.disk_full"),
        (errno.ENAMETOOLONG, "source.archive_unsafe"),
        (errno.EACCES, "source.io_error"),
    ],
)
def test_os_errors_get_accurate_codes(number: int, code: str) -> None:
    assert ga._os_error(OSError(number, "x")).code == code


def test_disk_full_while_writing_is_not_reported_as_a_corrupt_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*args: object, **kwargs: object) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ga.os, "open", full)
    prov, _ = provider(tmp_path, build())
    with pytest.raises(SourceProviderError) as info:
        prov.fetch(REPO, SHA)
    assert info.value.code == "source.disk_full"
    monkeypatch.undo()
    assert list((tmp_path / "cache" / "acme" / "orders").iterdir()) == []


def test_download_is_spooled_to_a_temporary_file_and_removed(tmp_path: Path) -> None:
    prov, _ = provider(tmp_path, build())
    prov.fetch(REPO, SHA)
    leftovers = [p.name for p in (tmp_path / "cache" / "acme" / "orders").iterdir()]
    assert sorted(leftovers) == [SHA, SHA + ".snapshot.json"]
