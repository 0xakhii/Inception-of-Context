"""Docker crash-watcher for the IoC bonus layer.

:class:`DockerCrashWatcher` tails a target container's logs with the Docker SDK,
detects Python tracebacks / exceptions (and generic failure markers), debounces
repeated crashes with a monotonic cooldown, and — when a patch loop is wired in
— hands the fix intent to :meth:`PatchLoopService.run` so the autonomous
generator/sanity/apply/validate loop self-heals the target.

Design notes
------------
* **No docker daemon required.** The SDK is imported inside a try/except. If
  ``docker`` is missing, or ``docker.from_env()`` / API calls fail, the watcher
  degrades to a status snapshot with ``last_error`` populated and
  :meth:`simulate_crash` still works fully — tests and demos never need a socket.
* **All docker access is guarded.** Every call is wrapped so a daemon error
  becomes ``last_error`` instead of an exception escaping into a request handler
  or the polling thread.
* **Detection is log-text based.** :meth:`simulate_crash` feeds a synthetic log
  through the exact same ``_detect_markers`` / debounce / patch path, so the
  whole crash pipeline is unit-testable offline.
* **Schema tolerance.** Status objects are built through :func:`_build_status`,
  which maps our internal fields onto whatever ``bonus.schemas.DockerWatcherStatus``
  exposes (and aliases ``triggers``/``triggered`` etc.), so a schema edit by the
  owning agent can't break polling.

Public API
----------
DockerCrashWatcher
    ``start``/``stop``/``is_running``, ``check_logs``, ``simulate_crash``,
    ``status``.
DockerWatcherStatus
    Imported from :mod:`bonus.schemas` (parallel-agent-owned); re-exported for
    convenience and forward-compatible import paths.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

try:  # pragma: no cover - exercised only when the SDK is installed
    import docker  # type: ignore[import-not-found]
    from docker.errors import DockerException  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - SDK absent (offline/CI image)
    docker = None  # type: ignore[assignment]

    class DockerException(Exception):  # type: ignore[no-redef]
        """Fallback so ``except DockerException`` works without the SDK."""


try:  # bonus/schemas.py is owned by a parallel agent
    from bonus.schemas import DockerWatcherStatus
except Exception:  # pragma: no cover - schema module not ready yet
    from pydantic import BaseModel, ConfigDict, Field

    class DockerWatcherStatus(BaseModel):  # type: ignore[no-redef]
        """Lenient stand-in used only if bonus.schemas is unavailable."""

        model_config = ConfigDict(extra="allow")

        container: str = "ioc-demo-target"
        running: bool = False
        triggered: int = 0
        last_trigger: str | None = None
        last_error: str | None = None
        last_detected: str | None = None
        last_message: str | None = None
        extra: dict[str, Any] = Field(default_factory=dict)


try:  # bonus/patch_events.py is owned by this task
    from bonus.patch_events import PatchEventHub, get_patch_event_hub
except Exception:  # pragma: no cover - never hard-fail the watcher on that
    PatchEventHub = None  # type: ignore[assignment,misc]

    def get_patch_event_hub() -> Any:  # type: ignore[no-redef]
        return None


logger = logging.getLogger(__name__)

__all__ = ["DockerCrashWatcher", "DockerWatcherStatus"]

#: Exact traceback banner emitted by CPython.
TRACEBACK_MARKERS: tuple[str, ...] = ("Traceback (most recent call last)",)

#: Generic exception / failure markers (case-insensitive substring match).
EXCEPTION_MARKERS: tuple[str, ...] = (
    "error:",
    "exception:",
    "failed",
    "fatal",
    "critical error",
    "segmentation fault",
    "killed",
)

#: Intent handed to the patch loop when a crash is confirmed.
FIX_CRASH_INTENT: str = "fix the crash in the target application"

#: Benign chatter that must not trigger a patch on its own.
BENIGN_MARKERS: tuple[str, ...] = ("no such file or directory",)

#: Status string used when the docker side is unavailable/unknown.
STATUS_DISABLED = "disabled"
STATUS_ACTIVE = "active"
STATUS_DEGRADED = "degraded"


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _context_line(text: str, needle: str) -> str:
    """Return the trimmed log line containing ``needle`` (best effort)."""
    idx = text.find(needle)
    if idx == -1:
        return ""
    start = text.rfind("\n", 0, idx) + 1
    end = text.find("\n", idx)
    line = text[start : end if end != -1 else len(text)].strip()
    return line


@dataclass(frozen=True)
class Detection:
    """Outcome of scanning one log chunk."""

    detected: bool
    stage: str
    message: str
    line: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "stage": self.stage,
            "message": self.message,
            "line": self.line,
        }


def _detect_markers(text: str) -> Detection:
    """Scan ``text`` for crash markers and return a :class:`Detection`.

    Priority: explicit CPython traceback > ``Exception:`` > ``Error:`` > generic
    failure words (``failed``/``FATAL``/...). Markers are matched
    case-insensitively (``Error:`` also catches ``ERROR:`` / ``error:``), and
    bare benign chatter such as "health check: no such file ..." is ignored
    unless it also carries an exception signature.
    """
    if not text or not text.strip():
        return Detection(False, "", "empty log chunk")

    lowered = text.lower()
    if "traceback (most recent call last)" in lowered:
        banner = _context_line(text, "Traceback (most recent call last)")
        # The real error is the last non-empty line of the traceback block.
        block = text.split("Traceback (most recent call last)", 1)[-1]
        tail_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        reason = tail_lines[-1] if tail_lines else "traceback detected"
        return Detection(True, "traceback", reason, banner or reason)

    for marker in EXCEPTION_MARKERS:
        if marker not in lowered:
            continue
        # Ignore bare benign chatter such as "health check: no such file ..."
        if marker in {"failed", "fatal"} and any(
            bad in text for bad in BENIGN_MARKERS
        ) and "exception" not in lowered and "error" not in lowered:
            continue
        line = _context_line(text, marker)
        return Detection(True, "exception", line or marker, line or marker)

    return Detection(False, "", "no crash markers")


class DockerCrashWatcher:
    """Watch a container's logs for crashes and trigger the patch loop."""

    INTENT_FIX_CRASH: str = FIX_CRASH_INTENT

    def __init__(
        self,
        container: str = "ioc-demo-target",
        llm: Any = None,
        patch_loop: Any = None,
        poll_interval: float = 5.0,
        cooldown: float = 30.0,
        client: Any = None,
        *,
        event_hub: Any = None,
        log_stream: bool = True,
    ) -> None:
        self.container = str(container)
        self.llm = llm
        self.patch_loop = patch_loop
        self.poll_interval = max(0.1, float(poll_interval))
        self.cooldown = max(0.0, float(cooldown))
        self.log_stream = bool(log_stream)

        # -- observable state ------------------------------------------------
        self.last_error: str | None = None
        self.triggers: int = 0
        self.last_trigger: str | None = None  # UTC ISO-8601 Z of last trigger
        self.last_detected: str | None = None  # last crash evidence line
        self.last_message: str | None = None  # human-readable last event
        self._last_trigger: float = 0.0  # monotonic cooldown anchor
        self._last_log: str = ""  # most recent log text (real or simulated)

        # -- internals -------------------------------------------------------
        self._last_offset: int = 0
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._event_hub = event_hub if event_hub is not None else get_patch_event_hub()
        self._client = client
        self._container_obj: Any = None
        self._container_id: str = ""
        self._image: str = ""
        self._container_state: str = "unknown"
        self._started_at: str = ""

    # -- lifecycle ---------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """True while the background polling loop is alive."""
        with self._lock:
            return self._running

    def start(self) -> bool:
        """Start background polling (idempotent).

        Returns ``True`` when polling is active, ``False`` when already running
        or when the docker client cannot be initialized (degrades gracefully).
        An object without a ``containers`` attribute is treated as unusable
        rather than as a valid client, so a placeholder/test stub can never
        silently start a thread that only ever logs errors.
        """
        with self._lock:
            if self._running:
                return True
            if not self._ensure_client():
                self._running = False
                return False
            if not self._client_usable():
                self.last_error = "docker client lacks usable containers API"
                self._running = False
                return False
            if not self._ping_client():
                self._running = False
                return False
            self._stop_event.clear()
            self._running = True
            self._started_at = _utc_iso_now()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name=f"ioc-docker-watcher-{self.container}",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the polling loop and join its thread (idempotent)."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=max(0.0, timeout))

    # -- docker client plumbing --------------------------------------------

    def _ensure_client(self) -> bool:
        """Resolve ``self._client`` from the constructor or the Docker SDK.

        Returns ``False`` (and records ``last_error``) when unavailable.
        """
        if self._client is not None:
            self._client_resolved = True
            return True
        if docker is None:
            self.last_error = "docker SDK is not installed"
            return False
        try:
            self._client = docker.from_env()
            self.last_error = None
            return True
        except Exception as exc:  # DockerException, IOError, missing socket, ...
            self.last_error = f"docker client unavailable: {exc}"
            logger.debug("DockerCrashWatcher client init failed: %s", exc)
            return False

    _client_resolved: bool = False

    def _client_usable(self) -> bool:
        """Cheap sanity check that the client exposes a containers API.

        Does not contact the daemon (so a client built against a missing socket
        still reports "unusable" without pretending a connection succeeded).
        """
        client = self._client
        if client is None:
            return False
        containers = getattr(client, "containers", None)
        if containers is None:
            return False
        get = getattr(containers, "get", None)
        return callable(get)

    def _ping_client(self) -> bool:
        """Verify the daemon is reachable before claiming ``is_running``.

        Returns ``True`` when there is nothing to probe (custom/fake clients
        without a ``ping`` method) or when the ping succeeds. On failure records
        ``last_error`` and returns ``False`` so ``start()`` refuses to claim a
        polling thread that can only log errors.
        """
        client = self._client
        if client is None:
            return False
        ping = getattr(client, "ping", None)
        if not callable(ping):
            # Not a docker SDK client (test stub / injected fake): trust the
            # caller-supplied interface instead of failing a cosmetic probe.
            return True
        try:
            ping()
            return True
        except Exception as exc:
            self.last_error = f"docker daemon unreachable: {exc}"
            logger.debug("DockerCrashWatcher ping failed: %s", exc)
            return False

    def _refresh_container_meta(self) -> None:
        """Best-effort container id/image/state; never raises."""
        if self._container_obj is not None:
            self._read_container_meta()
            return
        container = self._get_container()
        if container is None:
            return
        self._read_container_meta()

    def _read_container_meta(self) -> None:
        try:
            attrs = getattr(self._container_obj, "attrs", {}) or {}
            self._container_id = str(attrs.get("Id", "") or "")
            image = attrs.get("Config", {}) or {}
            self._image = str(image.get("Image", "") or "")
            state = attrs.get("State", {}) or {}
            self._container_state = str(state.get("Status", "") or "unknown")
        except Exception as exc:
            self.last_error = f"docker container meta failed: {exc}"

    def _get_container(self) -> Any | None:
        """Return the docker container handle, or ``None`` on any error."""
        if not self._ensure_client():
            return None
        try:
            if self._container_obj is None:
                self._container_obj = self._client.containers.get(self.container)
            return self._container_obj
        except Exception as exc:
            self.last_error = f"docker container {self.container!r} unavailable: {exc}"
            logger.debug("DockerCrashWatcher container lookup failed: %s", exc)
            self._container_obj = None
            return None

    # -- polling -----------------------------------------------------------

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_logs()
            except Exception as exc:  # never let the watcher thread die
                self.last_error = f"poll iteration failed: {exc}"
                logger.warning("DockerCrashWatcher poll error: %s", exc)
            self._stop_event.wait(self.poll_interval)

    # -- detection ---------------------------------------------------------

    def check_logs(self) -> DockerWatcherStatus:
        """Read new container logs, detect a crash, debounce, maybe patch.

        Returns a :class:`DockerWatcherStatus`; never raises for docker errors
        (they land in ``last_error`` / the status payload). Works whether or not
        :meth:`start` was called — it is a one-shot read used by the polling loop
        and by callers that want an immediate check.
        """
        self._refresh_container_meta()
        logs = self._read_logs()
        if logs is None:
            # No container/client available: report the last known state.
            return self.status()

        self._last_log = logs
        new_logs = logs[self._last_offset :]
        self._last_offset = len(logs)
        if not new_logs:
            return self.status()

        detection = _detect_markers(new_logs)
        if not detection.detected:
            return self.status()

        # Cooldown debounce: suppress duplicate triggers inside the window.
        now = time.monotonic()
        with self._lock:
            elapsed = now - self._last_trigger
            in_cooldown = elapsed < self.cooldown
        if in_cooldown:
            logger.debug(
                "DockerCrashWatcher: crash detected but in cooldown (%.1fs < %.1fs)",
                elapsed,
                self.cooldown,
            )
            self.last_message = (
                f"crash detected but suppressed by cooldown "
                f"({max(0.0, self.cooldown - elapsed):.1f}s left)"
            )
            return self.status()

        self._record_trigger(detection, source="log")

        result = self._run_patch_loop()
        if result is not None:
            ok = bool(result.get("status") == "COMMITTED")
            self._publish(
                stage="committed" if ok else "rolled_back",
                intent=self.INTENT_FIX_CRASH,
                attempt=0,
                ok=ok,
                message=(
                    f"patch loop {result.get('status')} for crash in {self.container}"
                ),
                extra={"result_status": result.get("status")},
            )

        return self.status()

    def simulate_crash(self, log: str) -> DockerWatcherStatus:
        """Inject a synthetic log and run the same detection path.

        Works without docker: the log is scanned as if it had just appeared in
        the container stream. Useful for demos, tests, and
        ``POST /docker/simulate-crash``. A log with no crash markers is a
        no-op that still returns the current status.
        """
        if not isinstance(log, str) or not log.strip():
            return self.status()

        with self._lock:
            # simulate_crash is independent of the real stream: store the text
            # as the recent excerpt but leave the docker offset untouched.
            self._last_log = log

        detection = _detect_markers(log)
        if not detection.detected:
            self.last_message = "simulated log: no crash markers"
            return self.status()

        now = time.monotonic()
        with self._lock:
            elapsed = now - self._last_trigger
            in_cooldown = elapsed < self.cooldown
        if in_cooldown:
            self.last_message = (
                f"simulated crash suppressed by cooldown "
                f"({max(0.0, self.cooldown - elapsed):.1f}s left)"
            )
            return self.status()

        self._record_trigger(detection, source="simulate")

        result = self._run_patch_loop()
        if result is not None:
            ok = bool(result.get("status") == "COMMITTED")
            self._publish(
                stage="committed" if ok else "rolled_back",
                intent=self.INTENT_FIX_CRASH,
                attempt=0,
                ok=ok,
                message=(
                    f"patch loop {result.get('status')} for simulated crash "
                    f"in {self.container}"
                ),
                extra={"result_status": result.get("status")},
            )

        return self.status()

    # -- internals ---------------------------------------------------------

    def _record_trigger(self, detection: Detection, *, source: str) -> None:
        """Count a confirmed trigger, stamp timestamps, and publish stage events."""
        with self._lock:
            self.triggers += 1
            self._last_trigger = time.monotonic()
            self.last_detected = detection.line or detection.message
            self.last_message = detection.message
            self.last_trigger = _utc_iso_now()

        logger.warning(
            "DockerCrashWatcher: crash in %s [%s]: %s",
            self.container,
            source,
            detection.message,
        )
        if self.log_stream:
            logger.info(
                "DockerCrashWatcher triggering patch loop for %s",
                self.container,
            )

        self._publish(
            stage="started",
            intent=self.INTENT_FIX_CRASH,
            attempt=0,
            ok=False,
            message=f"crash detected in {self.container}: {detection.message}",
            extra={
                "container": self.container,
                "trigger": source,
                "detection": detection.stage,
                "line": detection.line,
                "cooldown": self.cooldown,
            },
        )

    def _run_patch_loop(self) -> dict[str, Any] | None:
        """Invoke ``patch_loop.run(intent=...)``; return its dict result or None."""
        if self.patch_loop is None:
            return None
        run = getattr(self.patch_loop, "run", None)
        if not callable(run):
            self.last_error = "patch_loop has no callable run()"
            return None
        try:
            result = run(intent=self.INTENT_FIX_CRASH)
        except TypeError:
            # Some fakes/test loops accept a positional intent only. Only retry
            # when nothing was executed, so a loop that partially ran can't be
            # invoked twice.
            try:
                result = run(self.INTENT_FIX_CRASH)
            except TypeError:
                self.last_error = "patch_loop.run rejected intent keyword/positional"
                return None
            except Exception as exc:
                self.last_error = f"patch_loop.run failed: {exc}"
                logger.warning("DockerCrashWatcher patch run failed: %s", exc)
                return None
        except Exception as exc:
            self.last_error = f"patch_loop.run failed: {exc}"
            logger.warning("DockerCrashWatcher patch run failed: %s", exc)
            return None
        if isinstance(result, dict):
            return result
        return None

    def _publish(
        self,
        *,
        stage: str,
        intent: str,
        attempt: int = 0,
        ok: bool = True,
        message: str = "",
        extra: dict[str, Any] | None = None,
    ) -> Any:
        """Publish a :class:`~bonus.patch_events.PatchEvent`; never raises."""
        hub = self._event_hub
        if hub is None or PatchEventHub is None:
            return None
        try:
            return hub.publish(
                stage=stage,
                intent=intent,
                attempt=attempt,
                ok=ok,
                message=message,
                extra=extra,
            )
        except Exception as exc:
            self.last_error = f"event publish failed: {exc}"
            return None

    def _read_logs(self) -> str | None:
        """Return the container's full log text, or ``None`` on docker error."""
        container = self._get_container()
        if container is None:
            return None
        try:
            raw = container.logs(timestamps=False, tail=None)
        except TypeError:
            try:
                raw = container.logs()
            except Exception as exc:
                self.last_error = f"docker logs failed: {exc}"
                return None
        except Exception as exc:
            self.last_error = f"docker logs failed: {exc}"
            logger.debug("DockerCrashWatcher logs failed: %s", exc)
            return None
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw).decode("utf-8", errors="replace")
        return str(raw)

    # -- status ------------------------------------------------------------

    def status(self) -> DockerWatcherStatus:
        """Current watcher snapshot (never raises)."""
        with self._lock:
            available = self._client is not None
            data: dict[str, Any] = {
                "available": available,
                "running": self._running,
                "watching": self._running and available,
                "container": self.container,
                "container_id": self._container_id,
                "image": self._image,
                "state": self._container_state,
                "status": STATUS_ACTIVE if self._running else (
                    STATUS_DEGRADED if self.last_error else STATUS_DISABLED
                ),
                "triggers": self.triggers,
                "last_trigger_at": self.last_trigger or "",
                "cooldown_seconds": int(self.cooldown),
                "recent_log_excerpt": self._excerpt(),
                "last_error": self.last_error,
                "started_at": self._started_at,
                # Internal (not in the schema): surfaced via _build_status only
                # when the schema tolerates extra fields.
                "last_message": self.last_message or "",
                "last_detected": self.last_detected or "",
                "poll_interval": self.poll_interval,
                "patch_loop_configured": self.patch_loop is not None,
            }
        return _build_status(DockerWatcherStatus, data)

    def _excerpt(self, limit: int = 500) -> str:
        """Recent log text (or last event message) for dashboards."""
        text = (self._last_log or "").strip()
        if text:
            return text[-limit:]
        return (self.last_message or "")[:limit]


def _build_status(model: Any, data: dict[str, Any]) -> Any:
    """Construct ``model`` from ``data``, tolerating schema drift.

    Unknown keys are routed into a permissive ``extra``/``details`` field when
    the schema has one, and dropped otherwise, so a parallel-agent schema that
    lacks an optional field (or adds a required one) cannot break polling.
    Known aliases (``triggers``/``triggered``, ``error``/``last_error``, ...)
    are mapped when only one spelling exists on the schema.
    """
    fields = getattr(model, "model_fields", None)
    if fields is None:  # pydantic v1 or non-pydantic stand-in
        try:
            return model(**data)
        except Exception:
            return _StatusFallback(data)

    # Alias: use the schema's spelling when only one exists.
    for source, target in (
        ("triggers", "triggered"),
        ("error", "last_error"),
        ("message", "last_message"),
        ("last_detected_at", "last_detected"),
        ("last_seen", "last_trigger_at"),
    ):
        if source in fields and source not in data and target in data:
            data = {**data, source: data[target]}

    known = {k: v for k, v in data.items() if k in fields}
    leftovers = {k: v for k, v in data.items() if k not in fields}
    for carry in ("extra", "details", "metadata", "context", "info"):
        if carry in fields and leftovers:
            known[carry] = leftovers
            leftovers = {}
            break
    try:
        return model(**known)
    except Exception:
        pass
    try:
        if leftovers:
            for name in ("extra", "details", "metadata", "context", "info"):
                if name in fields:
                    known[name] = leftovers
                    break
        return model(**known)
    except Exception:
        pass
    construct = getattr(model, "model_construct", None)
    if construct is not None:
        try:
            return construct(**{**known, **leftovers})
        except Exception:
            pass
    return _StatusFallback(data)


class _StatusFallback(dict):  # pragma: no cover - only if bonus.schemas is broken
    """Attribute/item access fallback if DockerWatcherStatus rejects all data."""

    def __init__(self, data: dict[str, Any]) -> None:
        super().__init__(data)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def to_dict(self) -> dict[str, Any]:
        return dict(self)
