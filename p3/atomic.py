"""Byte-for-byte workspace snapshot manager and atomic *.ioc.tmp applier."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path

from p1.scanner import scan_workspace
from p3.schemas import PatchProposal


def compute_workspace_manifest(
    target_root: Path,
    exclude_paths: Sequence[Path] = (),
) -> dict[str, str]:
    """Return {rel_path: sha256_hex} for every indexable file in target_root."""
    root = Path(target_root).resolve()
    manifest: dict[str, str] = {}
    for item in scan_workspace(root, exclude_paths=exclude_paths):
        manifest[item.rel_path] = hashlib.sha256(item.abs_path.read_bytes()).hexdigest()
    return manifest


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write data to <target_path>.ioc.tmp on same volume, fsync, and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f"{target_path.name}.ioc.tmp"
    with tmp_path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, target_path)


class SnapshotManager:
    """Captures exact pre-loop file bytes and restores zero-drift state on failure."""

    def __init__(
        self,
        target_root: Path,
        exclude_paths: Sequence[Path] = (),
    ) -> None:
        self.target_root = Path(target_root).resolve()
        self.exclude_paths = tuple(Path(p).resolve() for p in exclude_paths)
        self._pre_manifest = compute_workspace_manifest(
            self.target_root,
            exclude_paths=self.exclude_paths,
        )
        # Map rel_path -> (existed_before_loop, raw_bytes_or_None, st_mode_or_None).
        self._baseline: dict[str, tuple[bool, bytes | None, int | None]] = {}
        self._created_dirs: list[Path] = []

    def record_before_write(self, rel_paths: Iterable[str]) -> None:
        """Snapshot every path before its first write in the patch loop."""
        for rel_path in rel_paths:
            if rel_path in self._baseline:
                continue
            abs_path = self.target_root / rel_path
            if abs_path.is_file():
                stat = abs_path.stat()
                self._baseline[rel_path] = (True, abs_path.read_bytes(), stat.st_mode)
            else:
                self._baseline[rel_path] = (False, None, None)

    def ensure_parent_dirs(self, abs_file: Path) -> None:
        """Create missing parent directories while tracking them for clean rollback."""
        missing: list[Path] = []
        cursor = abs_file.parent
        while cursor != self.target_root and not cursor.exists():
            missing.append(cursor)
            cursor = cursor.parent
        for directory in reversed(missing):
            directory.mkdir(exist_ok=True)
            if directory not in self._created_dirs:
                self._created_dirs.append(directory)

    def cleanup_temp_files(self) -> None:
        for tmp_file in self.target_root.rglob("*.ioc.tmp"):
            try:
                tmp_file.unlink()
            except OSError:
                pass

    def restore(self) -> None:
        """Restore every touched path back to its exact byte-for-byte pre-loop state."""
        self.cleanup_temp_files()

        for rel_path, (existed, raw_bytes, mode) in self._baseline.items():
            abs_path = self.target_root / rel_path
            if existed and raw_bytes is not None:
                _atomic_write_bytes(abs_path, raw_bytes)
                if mode is not None:
                    os.chmod(abs_path, mode & 0o777)
            elif abs_path.exists():
                abs_path.unlink()

        for directory in sorted(self._created_dirs, key=lambda p: len(p.parts), reverse=True):
            if not directory.is_dir():
                continue
            pycache = directory / "__pycache__"
            if pycache.is_dir():
                shutil.rmtree(pycache, ignore_errors=True)
            try:
                directory.rmdir()
            except OSError:
                pass

    def verify_manifest(self) -> bool:
        """Return True iff every indexable file on disk matches pre-loop SHA-256 hashes."""
        current = compute_workspace_manifest(
            self.target_root,
            exclude_paths=self.exclude_paths,
        )
        return current == self._pre_manifest


def apply_patch_atomically(
    patch: PatchProposal,
    target_root: Path,
    snapshot: SnapshotManager | None = None,
) -> None:
    """Stage all edits as *.ioc.tmp on the same volume, then commit atomically via os.replace."""
    root = Path(target_root).resolve()
    if snapshot is not None:
        snapshot.record_before_write(item.path for item in patch.files)

    staged: list[tuple[Path, Path]] = []
    try:
        # Phase 1: Stage every create/modify write to *.ioc.tmp before modifying any real file.
        for item in patch.files:
            if item.op not in ("create", "modify"):
                continue
            final_path = root / item.path
            if snapshot is not None:
                snapshot.ensure_parent_dirs(final_path)
            else:
                final_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = final_path.parent / f"{final_path.name}.ioc.tmp"
            with tmp_path.open("wb") as handle:
                handle.write(item.content.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            staged.append((tmp_path, final_path))

        # Phase 2: All temp files succeeded — atomically swap them into place.
        for tmp_path, final_path in staged:
            os.replace(tmp_path, final_path)

        for item in patch.files:
            if item.op == "delete":
                final_path = root / item.path
                if final_path.exists():
                    final_path.unlink()
    except Exception:
        for tmp_path, _ in staged:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        raise
