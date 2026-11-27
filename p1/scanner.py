"""Safe workspace file discovery and exclusion filtering for Part 1 indexing."""

from __future__ import annotations

import codecs
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "node_modules",
        ".git",
        "dist",
        "build",
        "venv",
        ".venv",
        "__pycache__",
        ".chroma",
        "chroma_data",
        ".ioc_snapshots",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "htmlcov",
        "site-packages",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".o",
        ".a",
        ".bin",
        ".gguf",
        ".onnx",
        ".safetensors",
        ".pt",
        ".pth",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".zst",
        ".whl",
        ".sqlite",
        ".sqlite3",
        ".db",
    }
)

PROBE_BYTES = 8192
MAX_FILE_BYTES = 1_048_576


@dataclass(frozen=True)
class ScannedFile:
    """Metadata for a single indexable text file inside the target workspace."""

    rel_path: str
    abs_path: Path
    size_bytes: int
    mtime_ns: int


def normalize_rel_path(abs_path: Path, target_root: Path) -> str | None:
    """Return a POSIX relative path if abs_path stays strictly within target_root."""
    try:
        if abs_path.is_symlink():
            return None
        root = Path(target_root).resolve()
        resolved = abs_path.resolve()
        rel = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    posix = rel.as_posix()
    return None if posix in ("", ".") else posix


def is_excluded_rel_path(rel_path: str) -> bool:
    """Check exclusion rules purely by relative path string (works on deleted files too)."""
    if not rel_path or rel_path in (".", ".."):
        return True
    normalized = rel_path.replace("\\", "/").lstrip("/")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        return True

    for directory in parts[:-1]:
        if (
            directory in EXCLUDED_DIR_NAMES
            or directory.startswith(".")
            or directory.endswith(".egg-info")
        ):
            return True

    filename = parts[-1]
    if (
        filename.startswith(".")
        or filename.endswith((".ioc.tmp", ".swp", ".swx", "~"))
        or Path(filename).suffix.lower() in BINARY_EXTENSIONS
    ):
        return True
    return False


def is_binary_file(abs_path: Path, probe_bytes: int = PROBE_BYTES) -> bool:
    """Detect binary content using null-byte checks and UTF-8 boundary-safe decoding."""
    try:
        with abs_path.open("rb") as handle:
            sample = handle.read(probe_bytes)
    except OSError:
        return True

    if b"\x00" in sample:
        return True
    if not sample:
        return False

    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        decoder.decode(sample, final=len(sample) < probe_bytes)
    except UnicodeDecodeError:
        return True
    return False


def _is_under_excluded(path: Path, resolved_excludes: tuple[Path, ...]) -> bool:
    if not resolved_excludes:
        return False
    try:
        resolved = path.resolve()
    except OSError:
        return True
    return any(
        resolved == excluded or resolved.is_relative_to(excluded)
        for excluded in resolved_excludes
    )


def _is_excluded_dir(
    dir_name: str,
    dir_path: Path,
    resolved_excludes: tuple[Path, ...],
) -> bool:
    if (
        dir_name in EXCLUDED_DIR_NAMES
        or dir_name.startswith(".")
        or dir_name.endswith(".egg-info")
        or dir_path.is_symlink()
    ):
        return True
    return _is_under_excluded(dir_path, resolved_excludes)


def should_index_file(
    abs_path: Path,
    target_root: Path,
    exclude_paths: Sequence[Path] = (),
    max_bytes: int = MAX_FILE_BYTES,
) -> bool:
    """Return True when abs_path is an eligible UTF-8 text/code file inside target_root."""
    if abs_path.is_symlink() or not abs_path.is_file():
        return False
    resolved_excludes = tuple(Path(p).resolve() for p in exclude_paths)
    if _is_under_excluded(abs_path, resolved_excludes):
        return False

    rel_path = normalize_rel_path(abs_path, target_root)
    if rel_path is None or is_excluded_rel_path(rel_path):
        return False

    try:
        size_bytes = abs_path.stat().st_size
    except OSError:
        return False
    if size_bytes > max_bytes:
        return False

    return not is_binary_file(abs_path)


def scan_workspace(
    target_root: Path,
    exclude_paths: Sequence[Path] = (),
    max_bytes: int = MAX_FILE_BYTES,
) -> list[ScannedFile]:
    """Walk target_root top-down, pruning excluded dirs and returning sorted ScannedFiles."""
    root = Path(target_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Target directory does not exist: {target_root}")

    resolved_excludes = tuple(Path(p).resolve() for p in exclude_paths)
    results: list[ScannedFile] = []

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not _is_excluded_dir(d, current_dir / d, resolved_excludes)
        )
        for filename in sorted(filenames):
            abs_file = current_dir / filename
            if not should_index_file(
                abs_file,
                root,
                exclude_paths=resolved_excludes,
                max_bytes=max_bytes,
            ):
                continue
            rel_path = normalize_rel_path(abs_file, root)
            if rel_path is None:
                continue
            stat = abs_file.stat()
            results.append(
                ScannedFile(
                    rel_path=rel_path,
                    abs_path=abs_file,
                    size_bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                )
            )

    results.sort(key=lambda item: item.rel_path)
    return results
