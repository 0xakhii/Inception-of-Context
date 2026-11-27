"""Incremental btrfs-resilient filesystem watcher and live SSE event hub for Part 1."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver

from p1.scanner import is_excluded_rel_path, scan_workspace, should_index_file
from p1.store import FileSyncResult, IndexStore


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class WatchActivityEvent:
    """Structured activity notification emitted when the index changes."""

    event_id: int
    timestamp: str
    action: str
    file_path: str
    added: int
    updated: int
    relocated: int
    deleted: int
    total_chunks: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventHub:
    """Thread-safe ring buffer and asyncio SSE fan-out hub for index events."""

    def __init__(self, max_history: int = 100) -> None:
        self._lock = threading.Lock()
        self._history: deque[WatchActivityEvent] = deque(maxlen=max_history)
        self._next_id = 1
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

    @staticmethod
    def _enqueue(queue: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
                queue.put_nowait(payload)
            except asyncio.QueueEmpty:
                pass

    def publish(
        self,
        *,
        action: str,
        file_path: str,
        added: int = 0,
        updated: int = 0,
        relocated: int = 0,
        deleted: int = 0,
        total_chunks: int = 0,
        message: str = "",
    ) -> WatchActivityEvent:
        with self._lock:
            event = WatchActivityEvent(
                event_id=self._next_id,
                timestamp=_utc_iso_now(),
                action=action,
                file_path=file_path,
                added=added,
                updated=updated,
                relocated=relocated,
                deleted=deleted,
                total_chunks=total_chunks,
                message=message,
            )
            self._next_id += 1
            self._history.append(event)
            payload = event.to_dict()
            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._enqueue, queue, payload)
            except RuntimeError:
                pass
        return event

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._history)[-max(1, limit) :]
        items.reverse()
        return [item.to_dict() for item in items]

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        entry = (loop, queue)
        with self._lock:
            self._subscribers.add(entry)
        try:
            yield queue
        finally:
            with self._lock:
                self._subscribers.discard(entry)


class _WatchdogBridge(FileSystemEventHandler):
    """Forwards watchdog filesystem events into ProjectWatcher's debounced queue."""

    def __init__(self, owner: ProjectWatcher) -> None:
        super().__init__()
        self._owner = owner

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._owner._notify_fs_path(Path(str(event.src_path)), is_dir=False)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._owner._notify_fs_path(Path(str(event.src_path)), is_dir=False)

    def on_deleted(self, event: FileSystemEvent) -> None:
        self._owner._notify_fs_path(Path(str(event.src_path)), is_dir=event.is_directory)

    def on_moved(self, event: FileSystemEvent) -> None:
        self._owner._notify_fs_path(Path(str(event.src_path)), is_dir=event.is_directory)
        dest_path = getattr(event, "dest_path", None)
        if dest_path:
            self._owner._notify_fs_path(Path(str(dest_path)), is_dir=event.is_directory)


class ProjectWatcher:
    """Watches target_root incrementally using watchdog + btrfs-safe polling sweep."""

    def __init__(
        self,
        target_root: Path,
        store: IndexStore,
        event_hub: EventHub | None = None,
        *,
        use_polling: bool = True,
        poll_interval: float = 1.0,
        debounce_seconds: float = 0.20,
        reconcile_interval: float = 1.5,
    ) -> None:
        self.target_root = Path(target_root).resolve()
        self.store = store
        self.event_hub = event_hub or EventHub()
        self.use_polling = use_polling
        self.poll_interval = max(0.05, poll_interval)
        self.debounce_seconds = max(0.02, debounce_seconds)
        self.reconcile_interval = max(0.10, reconcile_interval)

        self._lock = threading.RLock()
        self._pending: dict[str, float] = {}
        self._known_stats: dict[str, tuple[int, int]] = {}
        self._pause_depth = 0
        self._running = False
        self._stop_event = threading.Event()
        self._observer: Any | None = None
        self._worker_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._pause_depth > 0

    @property
    def mode_label(self) -> str:
        return "polling+reconcile" if self.use_polling else "inotify+reconcile"

    def refresh_baseline(self) -> None:
        """Snapshot current workspace file stats so unchanged files are skipped on sweeps."""
        scanned = scan_workspace(self.target_root, exclude_paths=[self.store.chroma_dir])
        stats = {item.rel_path: (item.mtime_ns, item.size_bytes) for item in scanned}
        with self._lock:
            self._known_stats = stats

    def pause(self) -> None:
        with self._lock:
            self._pause_depth += 1

    def resume(self) -> None:
        should_refresh = False
        with self._lock:
            if self._pause_depth > 0:
                self._pause_depth -= 1
            if self._pause_depth == 0:
                self._pending.clear()
                should_refresh = True
        if should_refresh:
            self.refresh_baseline()

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Temporarily pause background indexing (used by Part 3 during speculative retries)."""
        self.pause()
        try:
            yield
        finally:
            self.resume()

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self.refresh_baseline()
            self._stop_event.clear()

            observer = (
                PollingObserver(timeout=self.poll_interval)
                if self.use_polling
                else Observer()
            )
            observer.schedule(_WatchdogBridge(self), str(self.target_root), recursive=True)
            observer.start()

            self._observer = observer
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="ioc-project-watcher",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            observer = self._observer
            worker = self._worker_thread
            self._observer = None
            self._worker_thread = None

        if observer is not None:
            observer.stop()
            observer.join(timeout=timeout)
        if worker is not None:
            worker.join(timeout=timeout)

    def _rel_from_fs_path(self, abs_path: Path) -> str | None:
        try:
            rel = abs_path.resolve().relative_to(self.target_root)
        except (OSError, ValueError):
            try:
                rel = abs_path.relative_to(self.target_root)
            except ValueError:
                return None
        posix = rel.as_posix()
        return None if posix in ("", ".") else posix

    def _notify_fs_path(self, abs_path: Path, *, is_dir: bool) -> None:
        if self.is_paused:
            return
        rel = self._rel_from_fs_path(abs_path)
        if rel is None:
            return
        if is_dir:
            # Directory deletions/renames can affect multiple files; trigger immediate sweep.
            self._schedule_reconcile_soon()
            return
        if is_excluded_rel_path(rel):
            return
        with self._lock:
            self._pending[rel] = time.monotonic() + self.debounce_seconds

    def _schedule_reconcile_soon(self) -> None:
        with self._lock:
            for path in list(self._known_stats):
                self._pending.setdefault(path, time.monotonic() + self.debounce_seconds)

    def _emit_result(self, action: str, result: FileSyncResult) -> None:
        if not result.changed:
            return
        parts: list[str] = []
        if result.added:
            parts.append(f"+{result.added} added")
        if result.updated:
            parts.append(f"~{result.updated} updated")
        if result.relocated:
            parts.append(f"↕{result.relocated} relocated")
        if result.deleted:
            parts.append(f"-{result.deleted} deleted")
        summary = ", ".join(parts) if parts else "synced"
        self.event_hub.publish(
            action=action,
            file_path=result.file_path,
            added=result.added,
            updated=result.updated,
            relocated=result.relocated,
            deleted=result.deleted,
            total_chunks=result.total_chunks,
            message=f"{action} {result.file_path} ({summary})",
        )

    def _process_rel_path(self, rel_path: str) -> None:
        if self.is_paused or is_excluded_rel_path(rel_path):
            return
        abs_path = self.target_root / rel_path
        with self._lock:
            was_known = rel_path in self._known_stats

        if abs_path.exists() and should_index_file(
            abs_path,
            self.target_root,
            exclude_paths=[self.store.chroma_dir],
        ):
            stat = abs_path.stat()
            action = "modified" if was_known else "created"
            result = self.store.sync_file(abs_path, rel_path)
            with self._lock:
                self._known_stats[rel_path] = (stat.st_mtime_ns, stat.st_size)
            self._emit_result(action, result)
            return

        result = self.store.remove_file(rel_path)
        with self._lock:
            self._known_stats.pop(rel_path, None)
        self._emit_result("deleted", result)

    def reconcile_once(self) -> None:
        """Stat-sweep workspace to catch any missed events or deleted files on btrfs/overlay."""
        if self.is_paused or not self.target_root.is_dir():
            return
        scanned = scan_workspace(self.target_root, exclude_paths=[self.store.chroma_dir])
        scanned_map = {item.rel_path: item for item in scanned}

        with self._lock:
            prev_stats = dict(self._known_stats)
        indexed_paths = set(self.store.file_chunk_counts().keys())
        tracked_paths = set(prev_stats.keys()) | indexed_paths

        for rel_path in sorted(tracked_paths - set(scanned_map.keys())):
            if self.is_paused:
                return
            result = self.store.remove_file(rel_path)
            with self._lock:
                self._known_stats.pop(rel_path, None)
            self._emit_result("deleted", result)

        for rel_path, item in scanned_map.items():
            if self.is_paused:
                return
            sig = (item.mtime_ns, item.size_bytes)
            if prev_stats.get(rel_path) != sig or rel_path not in indexed_paths:
                action = "modified" if rel_path in prev_stats else "created"
                result = self.store.sync_file(item.abs_path, rel_path)
                with self._lock:
                    self._known_stats[rel_path] = sig
                self._emit_result(action, result)

    def _worker_loop(self) -> None:
        next_reconcile = time.monotonic() + self.reconcile_interval
        while not self._stop_event.wait(0.05):
            if self.is_paused:
                next_reconcile = time.monotonic() + self.reconcile_interval
                continue

            now = time.monotonic()
            due_paths: list[str] = []
            with self._lock:
                for rel_path, due in list(self._pending.items()):
                    if due <= now:
                        due_paths.append(rel_path)
                        self._pending.pop(rel_path, None)

            for rel_path in sorted(due_paths):
                if self.is_paused or self._stop_event.is_set():
                    break
                self._process_rel_path(rel_path)

            if time.monotonic() >= next_reconcile:
                self.reconcile_once()
                next_reconcile = time.monotonic() + self.reconcile_interval
