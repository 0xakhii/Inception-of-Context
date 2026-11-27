"""Unit tests for p1.scanner workspace discovery and exclusion rules."""

from __future__ import annotations

from pathlib import Path

from p1.scanner import (
    PROBE_BYTES,
    is_binary_file,
    is_excluded_rel_path,
    scan_workspace,
)


def test_scan_demo_seed_discovers_exact_files() -> None:
    demo_seed = Path(__file__).resolve().parents[1] / "demo_seed"
    scanned = scan_workspace(demo_seed)
    assert [item.rel_path for item in scanned] == [
        "README.md",
        "ioc.config.yml",
        "main.py",
        "notes/__init__.py",
        "notes/cli.py",
        "notes/service.py",
        "notes/storage.py",
        "tests/test_service.py",
    ]


def test_prunes_excluded_and_hidden_directories(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text("print('ok')\n", encoding="utf-8")

    for excluded_dir, filename in [
        ("node_modules/pkg", "index.js"),
        (".git", "config"),
        ("venv/lib", "x.py"),
        (".venv", "x.py"),
        ("dist", "app.js"),
        ("build", "out.py"),
        ("__pycache__", "a.cpython-312.pyc"),
        (".secret", "key.txt"),
        ("custom_chroma", "chroma.sqlite3"),
    ]:
        target_dir = tmp_path / excluded_dir
        target_dir.mkdir(parents=True)
        (target_dir / filename).write_text("ignored\n", encoding="utf-8")

    scanned = scan_workspace(tmp_path, exclude_paths=[tmp_path / "custom_chroma"])
    assert [item.rel_path for item in scanned] == ["src/ok.py"]


def test_skips_binaries_temp_files_and_outside_symlinks(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside_secret.py"
    outside.write_text("SECRET = '123'\n", encoding="utf-8")

    (workspace / "good.py").write_text("x = 1\n", encoding="utf-8")
    (workspace / "elf_bin").write_bytes(b"\x7fELF\x00\x01\x02")
    (workspace / "bad_utf8.txt").write_bytes(b"\xff\xfe\xfd")
    (workspace / "main.py.ioc.tmp").write_text("temp\n", encoding="utf-8")
    (workspace / ".main.py.swp").write_text("swap\n", encoding="utf-8")
    (workspace / "link.py").symlink_to(outside)

    scanned = scan_workspace(workspace)
    assert [item.rel_path for item in scanned] == ["good.py"]


def test_utf8_multibyte_across_probe_boundary_is_not_flagged_binary(
    tmp_path: Path,
) -> None:
    # Place a 3-byte UTF-8 symbol ("▶", \xe2\x96\xb6) straddling byte PROBE_BYTES (8192).
    prefix = b"a" * (PROBE_BYTES - 1)
    marker = "▶".encode("utf-8")
    content = prefix + marker + b" # trailing comment\n"

    target = tmp_path / "unicode_boundary.py"
    target.write_bytes(content)

    assert is_binary_file(target) is False
    scanned = scan_workspace(tmp_path)
    assert [item.rel_path for item in scanned] == ["unicode_boundary.py"]


def test_is_excluded_rel_path_works_for_deleted_files() -> None:
    assert is_excluded_rel_path("notes/service.py") is False
    assert is_excluded_rel_path(".git/HEAD") is True
    assert is_excluded_rel_path("node_modules/pkg/index.js") is True
    assert is_excluded_rel_path("main.py.ioc.tmp") is True
    assert is_excluded_rel_path("notes/__pycache__/service.cpython-312.pyc") is True
    assert is_excluded_rel_path("../escape.py") is True
