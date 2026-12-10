"""Thread-safe patch-loop event hub for the IoC bonus layer.

``PatchEventHub`` is a tiny ring buffer plus an asyncio subscriber fan-out that
mirrors :class:`p1.watcher.EventHub`: a ``threading.Lock`` guards a bounded
``deque`` of frozen dataclass events and a set of ``(loop, asyncio.Queue)``
subscriptions, and :meth:`PatchEventHub.publish` delivers events to every
subscriber loop with ``loop.call_soon_threadsafe`` so producers running on
worker threads never touch asyncio primitives directly.

Events are consumed by the SSE dashboard (``GET /patch/events``) and by any
caller that wants the last N stages for a snapshot/replay.

Public API
----------
PatchEvent
    Frozen dataclass describing one stage transition.
PatchEventHub
    ``publish`` / ``recent`` / ``subscribe`` hub.
get_patch_event_hub
    Process-wide default hub shared with :mod:`bonus.docker_watcher`.
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

PatchStage = Literal[
    "started",
    "generating",
    "sanity_check",
    "applying",
    "validating",
    "committing",
    "committed",
    "rolled_back",
    "dry_run",
    "synced",
]

#: Canonical stage order (not exhaustive semantics, just the closed vocabulary).
STAGES: tuple[str, ...] = (
    "started",
    "generating",
    "sanity_check",
    "applying",
    "validating",
    "committing",
    "committed",
    "rolled_back",
    "dry_run",
    "synced",
)

#: Friendly aliases mapped onto the canonical vocabulary.
_STAGE_ALIASES: dict[str, str] = {
    "start": "started",
    "rollback": "rolled_back",
    "rollbacked": "rolled_back",
    "dryrun": "dry_run",
    "dry": "dry_run",
    "validating_patch": "validating",
    "sanity": "sanity_check",
    "applying_patch": "applying",
    "generating_patch": "generating",
    "committing_patch": "committing",
    "sync": "synced",
    "completed": "committed",
}


def _utc_iso_now() -> str:
    """UTC ISO-8601 timestamp with a ``Z`` suffix (second precision)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_stage(stage: str) -> str:
    """Return the canonical stage name, raising :class:`ValueError` if unknown."""
    if not isinstance(stage, str):
        raise ValueError(f"stage must be a string, got {type(stage).__name__}")
    key = stage.strip().lower()
    canonical = _STAGE_ALIASES.get(key, key)
    if canonical not in STAGES:
        allowed = ", ".join(STAGES)
        raise ValueError(f"unknown patch stage {stage!r}; expected one of: {allowed}")
    return canonical


@dataclass(frozen=True)
class PatchEvent:
    """One patch-loop stage transition (immutable value object)."""

    event_id: int
    timestamp: str
    stage: str
    intent: str
    attempt: int = 0
    ok: bool = True
    message: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Frozen dataclasses cannot be assigned to, so normalize through the
        # sanctioned escape hatch; keeps externally constructed events clean.
        object.__setattr__(self, "stage", normalize_stage(self.stage))
        object.__setattr__(self, "attempt", int(self.attempt))
        object.__setattr__(self, "ok", bool(self.ok))
        if not isinstance(self.extra, dict):
            object.__setattr__(self, "extra", dict(self.extra or {}))
        else:
            object.__setattr__(self, "extra", dict(self.extra))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (includes the ``extra`` mapping)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatchEvent":
        """Rebuild an event from a mapping (unknown keys are ignored)."""
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        payload = {k: v for k, v in dict(data).items() if k in known}
        return cls(**payload)

    def __str__(self) -> str:  # pragma: no cover - convenience only
        flag = "ok" if self.ok else "FAIL"
        return f"#{self.event_id} {self.timestamp} {self.stage} attempt={self.attempt} {flag}: {self.message}"


class PatchEventPayload(dict):
    """Dict-compatible event payload that also supports attribute access.

    Subscribers get something that works both as ``event["stage"]`` (SSE/JSON
    friendly, identical to :meth:`PatchEvent.to_dict`) and as ``event.stage``.
    """

    __slots__ = ()

    @classmethod
    def from_event(cls, event: PatchEvent) -> "PatchEventPayload":
        return cls(event.to_dict())

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:  # pragma: no cover - trivial
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


class PatchEventHub:
    """Thread-safe ring buffer and asyncio SSE fan-out for patch events."""

    def __init__(self, max_history: int = 300) -> None:
        if max_history < 1:
            raise ValueError("max_history must be >= 1")
        self._lock = threading.Lock()
        self._history: deque[PatchEvent] = deque(maxlen=max_history)
        self._next_id = 1
        self._subscribers: set[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[PatchEventPayload]]
        ] = set()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _enqueue(
        queue: asyncio.Queue[PatchEventPayload],
        payload: PatchEventPayload,
    ) -> None:
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            # Slow consumer: drop the oldest event so the newest wins.
            try:
                queue.get_nowait()
                queue.put_nowait(payload)
            except asyncio.QueueEmpty:  # pragma: no cover - raced with put
                pass

    # -- publishing --------------------------------------------------------

    def publish(
        self,
        *,
        stage: str,
        intent: str,
        attempt: int = 0,
        ok: bool = True,
        message: str = "",
        extra: dict[str, Any] | None = None,
    ) -> PatchEvent:
        """Append an event to the ring buffer and fan it out to subscribers.

        Safe to call from any thread. Returns the stored :class:`PatchEvent`.
        """
        with self._lock:
            event = PatchEvent(
                event_id=self._next_id,
                timestamp=_utc_iso_now(),
                stage=normalize_stage(stage),
                intent=intent,
                attempt=int(attempt),
                ok=bool(ok),
                message=message or "",
                extra=dict(extra) if extra else {},
            )
            self._next_id += 1
            self._history.append(event)
            payload = PatchEventPayload.from_event(event)
            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            try:
                if loop.is_closed():
                    continue
                loop.call_soon_threadsafe(self._enqueue, queue, payload)
            except RuntimeError:
                # Loop was closed or not yet running: drop the delivery.
                continue
        return event

    # -- reading -----------------------------------------------------------

    def recent(self, limit: int = 30, *, newest_first: bool = True) -> list[dict[str, Any]]:
        """Return the last ``limit`` events as dicts.

        Default order is newest-first (mirrors :meth:`p1.watcher.EventHub.recent`),
        which is what dashboards want for a "latest activity" panel. Pass
        ``newest_first=False`` for chronological order.
        """
        with self._lock:
            items = list(self._history)[-max(1, int(limit)) :]
        if newest_first:
            items.reverse()
        return [PatchEventPayload.from_event(item) for item in items]

    def history(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Chronological (oldest-first) view; ``limit=None`` returns everything."""
        with self._lock:
            items = list(self._history)
        if limit is not None:
            items = items[-max(1, int(limit)) :]
        return [PatchEventPayload.from_event(item) for item in items]

    def count(self) -> int:
        """Number of events currently retained in the ring buffer."""
        with self._lock:
            return len(self._history)

    def clear(self) -> None:
        """Drop retained events (subscribers are untouched)."""
        with self._lock:
            self._history.clear()

    # -- subscriptions -----------------------------------------------------

    @asynccontextmanager
    async def subscribe(
        self,
        *,
        maxsize: int = 256,
    ) -> AsyncIterator[asyncio.Queue[PatchEventPayload]]:
        """Async context manager yielding a queue of new events.

        Events published before the subscription is established are not
        replayed (use :meth:`recent` for a snapshot). The queue is removed from
        the fan-out when the block exits, including on error/cancel.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[PatchEventPayload] = asyncio.Queue(maxsize=max(1, int(maxsize)))
        entry = (loop, queue)
        with self._lock:
            self._subscribers.add(entry)
        try:
            yield queue
        finally:
            with self._lock:
                self._subscribers.discard(entry)

    async def subscribe_events(
        self,
    ) -> AsyncIterator[PatchEvent]:
        """Async iterator of :class:`PatchEvent` objects (typed convenience)."""
        async with self.subscribe() as queue:
            while True:
                payload = await queue.get()
                yield PatchEvent.from_dict(dict(payload))


#: Process-wide default hub so unrelated components (e.g. the docker watcher)
#: and the SSE dashboard share one fan-out.
_default_hub: PatchEventHub | None = None
_default_hub_lock = threading.Lock()


def get_patch_event_hub() -> PatchEventHub:
    """Return (creating on first use) the process-wide default :class:`PatchEventHub`."""
    global _default_hub
    if _default_hub is None:
        with _default_hub_lock:
            if _default_hub is None:
                _default_hub = PatchEventHub()
    return _default_hub


def reset_patch_event_hub() -> PatchEventHub:
    """Replace and return the default hub (mainly useful in tests)."""
    global _default_hub
    with _default_hub_lock:
        _default_hub = PatchEventHub()
        return _default_hub


__all__ = [
    "PatchStage",
    "STAGES",
    "PatchEvent",
    "PatchEventPayload",
    "PatchEventHub",
    "get_patch_event_hub",
    "reset_patch_event_hub",
    "normalize_stage",
]
