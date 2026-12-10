#!/usr/bin/env python3
"""Standalone demo target for the IoC bonus Docker crash-watcher.

Runs inside the ``demo-target`` container as::

    python /app/bonus/demo_target.py

The script:

* puts ``/workspace`` (and ``/app/bonus``) on ``sys.path``;
* imports and exercises the demo application from ``/workspace`` (default module
  ``main``) or falls back to a tiny self-contained demo app when it cannot be loaded;
* prints timestamped, periodic output so container logs stay alive;
* serves a few stdlib HTTP control endpoints (``/health``, ``/run``, ``/crash``)
  from a background thread;
* exits non-zero with a full Python traceback on a crash trigger, so the
  architect container's ``DockerCrashWatcher`` can detect it and self-heal.

Crash triggers (any one):
  * ``DEMO_CRASH=1`` (or any non-false value) after ``DEMO_CRASH_DELAY_S`` seconds
    (default 3) or after ``DEMO_CRASH_AFTER`` successful iterations;
  * the trigger file ``/tmp/demo_crash`` (``DEMO_CRASH_FLAG`` overrides);
  * ``POST /crash`` or ``GET /crash`` on the control server;
  * ``POST /run?crash=1``.

Dependency-light: standard library only. Never swallows a triggered crash -- the
full traceback is printed to stderr and the process exits with status 1.
"""

from __future__ import annotations

import importlib
import json
import os
import signal
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

WORKSPACE = Path(os.environ.get("DEMO_WORKSPACE", "/workspace"))
BONUS_DIR = Path(os.environ.get("DEMO_BONUS_DIR", "/app/bonus"))
MAIN_MODULE = os.environ.get("DEMO_MAIN_MODULE", "main")
CONTROL_HOST = os.environ.get("DEMO_CONTROL_HOST", "0.0.0.0")
CONTROL_PORT = int(os.environ.get("DEMO_CONTROL_PORT", "8765"))
DEMO_PERIOD_S = float(os.environ.get("DEMO_PERIOD_S", "5"))
DEMO_NO_HTTP = os.environ.get("DEMO_NO_HTTP", "0") not in ("1", "true", "True", "yes")
DEMO_CRASH_ENV = os.environ.get("DEMO_CRASH", "0")
DEMO_CRASH_DELAY_S = float(os.environ.get("DEMO_CRASH_DELAY_S", "3"))
DEMO_CRASH_AFTER = os.environ.get("DEMO_CRASH_AFTER", "")
DEMO_CRASH_FLAG = Path(os.environ.get("DEMO_CRASH_FLAG", "/tmp/demo_crash"))
DEMO_CRASH_MESSAGE = os.environ.get(
    "DEMO_CRASH_MESSAGE",
    "DEMO_CRASH: simulated unhandled exception inside demo-target (crash watcher self-heal test)",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message: str) -> None:
    """Timestamped stdout/stderr line, flushed immediately (docker logs)."""
    print(f"{_timestamp()} [demo_target] {message}", file=sys.stderr, flush=True)


def _is_truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() not in ("", "0", "false", "no", "off")


def _bootstrap_path() -> None:
    """Ensure the workspace and bonus dir are importable (docker mount paths)."""
    for entry in (str(WORKSPACE), str(BONUS_DIR), "/app", str(Path(__file__).resolve().parent)):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)


def _load_workspace_demo() -> Any:
    """Import the demo application from /workspace, or return a fallback."""
    _bootstrap_path()
    try:
        if not WORKSPACE.is_dir():
            raise FileNotFoundError(f"workspace not found: {WORKSPACE}")
        module = importlib.import_module(MAIN_MODULE)
        log(f"imported demo app from {WORKSPACE / (MAIN_MODULE + '.py')} "
            f"(module={MAIN_MODULE}, attrs={sorted(a for a in dir(module) if not a.startswith('_'))[:12]})")
        return module
    except Exception as exc:
        log(f"could not import {MAIN_MODULE} from {WORKSPACE}: {exc}")
        log("falling back to the built-in self-contained demo app")
        return _FallbackDemo()


class _FallbackDemo:
    """Small dependency-free demo application used when /workspace/main.py is absent."""

    def greet(self, name: str) -> str:
        return f"Hello, {name}!"

    def farewell(self, name: str) -> str:
        return f"Goodbye, {name}!"

    def quote(self, name: str) -> str:
        return f"{name}, you are the best!"

    def additional_message(self, name: str) -> str:
        return f"Remember to take breaks, {name}!"

    def main(self, argv: list[str] | None = None) -> int:
        name = (argv or ["User"])[0]
        print(self.greet(name))
        print(self.farewell(name))
        print(self.quote(name))
        print(self.additional_message(name))
        return 0

    @property
    def app(self) -> None:
        return None


def _demo_function(module: Any, name: str, *args: Any) -> Any:
    fn = getattr(module, name, None)
    if callable(fn):
        return fn(*args)
    obj = getattr(module, "app", None)
    fn2 = getattr(obj, name, None) if obj is not None else None
    if callable(fn2):
        return fn2(*args)
    raise AttributeError(name)


def _exercise_once(module: Any) -> dict[str, Any]:
    """Run the demo app's happy path and return printable results."""
    results: dict[str, Any] = {}
    for name, args in (
        ("greet", ("Alice",)),
        ("farewell", ("Alice",)),
        ("quote", ("Alice",)),
        ("additional_message", ("Alice",)),
    ):
        try:
            results[name] = str(_demo_function(module, name, *args))
        except Exception as exc:
            results[name] = f"<error: {exc}>"
    # CLI entry, when present: exercises main.py's actual entry point.
    main_fn = getattr(module, "main", None)
    if callable(main_fn):
        try:
            output = main_fn([])
            results["main_exit"] = int(output) if isinstance(output, int) else 0
        except SystemExit as exc:  # pragma: no cover - CLI defensive
            results["main_exit"] = int(exc.code or 0)
        except Exception as exc:
            results["main_exit"] = f"<error: {exc}>"
    return results


def _format_results(results: dict[str, Any]) -> str:
    return " | ".join(f"{key}={value}" for key, value in results.items())


def _crash(message: str, *, why: str) -> None:
    """Log the trigger and raise, so the top-level handler prints a traceback."""
    log(f"CRASH TRIGGERED ({why}): {message}")
    log(f"crash flag: DEMO_CRASH={DEMO_CRASH_ENV!r} DEMO_CRASH_AFTER={DEMO_CRASH_AFTER!r} "
        f"flag_file={DEMO_CRASH_FLAG} exists={DEMO_CRASH_FLAG.exists()}")
    raise RuntimeError(message)


class DemoTarget:
    """Owns the demo app, the periodic loop, and the crash-trigger state."""

    def __init__(self) -> None:
        self.module = _load_workspace_demo()
        self.started = time.monotonic()
        self.iterations = 0
        self._crash_requested = threading.Event()
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None

    # -- triggers -------------------------------------------------------------------

    def check_triggers(self) -> str | None:
        """Return a reason string if a crash should happen now."""
        if _is_truthy(DEMO_CRASH_ENV):
            return "DEMO_CRASH env var"
        if DEMO_CRASH_FLAG.exists():
            return f"trigger file {DEMO_CRASH_FLAG}"
        if DEMO_CRASH_AFTER.isdigit() and self.iterations >= int(DEMO_CRASH_AFTER):
            return f"DEMO_CRASH_AFTER={DEMO_CRASH_AFTER} iterations reached"
        if self._crash_requested.is_set():
            return "control endpoint /crash"
        return None

    def request_crash(self, reason: str) -> None:
        log(f"crash requested via control endpoint: {reason}")
        self._crash_requested.set()

    # -- demo execution -------------------------------------------------------------

    def run_once(self) -> dict[str, Any]:
        self.iterations += 1
        results = _exercise_once(self.module)
        log(f"iteration={self.iterations} uptime={time.monotonic() - self.started:.1f}s "
            f"files={len(list(WORKSPACE.rglob('*'))) if WORKSPACE.is_dir() else 0} "
            f"results: {_format_results(results)}")
        return results

    # -- HTTP control server --------------------------------------------------------

    def _start_http(self) -> None:
        target = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "IoCDemoTarget/1.0"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                log(f"http {self.address_string()} {format % args}")

            def _send(self, code: int, payload: Any, content_type: str = "application/json") -> None:
                body = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/health", "/healthz"):
                    self._send(200, {
                        "status": "ok",
                        "service": "demo-target",
                        "uptime_s": round(time.monotonic() - target.started, 1),
                        "iterations": target.iterations,
                        "workspace": str(WORKSPACE),
                    })
                    return
                if path in ("/crash", "/trigger/crash"):
                    target.request_crash(f"GET {self.path}")
                    self._send(200, {"status": "crash_requested", "path": self.path})
                    return
                if path == "/":
                    self._send(200, {
                        "endpoints": ["/health", "/run", "/crash", "/trigger/crash"],
                        "workspace": str(WORKSPACE),
                        "demo_module": MAIN_MODULE,
                    })
                    return
                if path == "/run":
                    try:
                        results = target.run_once()
                        self._send(200, {"status": "ok", "iterations": target.iterations, "results": results})
                    except Exception:
                        log(traceback.format_exc())
                        self._send(500, {"status": "error", "traceback": traceback.format_exc()})
                    return
                self._send(404, {"status": "not_found", "path": path})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/crash":
                    target.request_crash(f"POST {self.path}")
                    self._send(200, {"status": "crash_requested", "path": self.path})
                    return
                if path == "/run":
                    length = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(length) if length else b"{}"
                    try:
                        payload = json.loads(raw or b"{}")
                    except json.JSONDecodeError:
                        payload = {}
                    if payload.get("crash"):
                        target.request_crash("POST /run crash=1")
                        self._send(200, {"status": "crash_requested"})
                        return
                    try:
                        results = target.run_once()
                        self._send(200, {"status": "ok", "iterations": target.iterations, "results": results})
                    except Exception:
                        log(traceback.format_exc())
                        self._send(500, {"status": "error", "traceback": traceback.format_exc()})
                    return
                self._send(404, {"status": "not_found", "path": path})

        try:
            self._server = ThreadingHTTPServer((CONTROL_HOST, CONTROL_PORT), Handler)
        except OSError as exc:
            log(f"could not start control server on {CONTROL_HOST}:{CONTROL_PORT}: {exc}")
            self._server = None
            return
        self._server_thread = threading.Thread(
            target=self._server.serve_forever, name="demo-control-http", daemon=True
        )
        self._server_thread.start()
        log(f"control server listening on {CONTROL_HOST}:{CONTROL_PORT} "
            f"(POST /crash or touch {DEMO_CRASH_FLAG} to crash)")

    def _stop_http(self) -> None:
        server = self._server
        if server is None:
            return
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass

    # -- lifecycle ------------------------------------------------------------------

    def run(self) -> int:
        if not DEMO_NO_HTTP:
            self._start_http()

        log(f"demo target starting (workspace={WORKSPACE}, module={MAIN_MODULE}, "
            f"period={DEMO_PERIOD_S}s, crash_env={DEMO_CRASH_ENV!r})")
        if not WORKSPACE.is_dir():
            log(f"WARNING: workspace {WORKSPACE} does not exist; using fallback demo app")

        stopping = threading.Event()

        def _handle_signal(signum: int, _frame: Any) -> None:
            log(f"received signal {signum}; shutting down gracefully")
            stopping.set()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        crash_reason: str | None = None
        # Optional grace period before an env-triggered crash so logs contain a few
        # healthy iterations first (useful when eyeballing docker logs).
        crash_deadline = (
            time.monotonic() + DEMO_CRASH_DELAY_S if _is_truthy(DEMO_CRASH_ENV) else None
        )
        try:
            while not stopping.is_set():
                if (reason := self.check_triggers()) is not None:
                    crash_reason = reason
                    break
                if crash_deadline is not None and time.monotonic() >= crash_deadline:
                    crash_reason = f"DEMO_CRASH after {DEMO_CRASH_DELAY_S:g}s"
                    break

                self.run_once()
                stopping.wait(DEMO_PERIOD_S)
        except Exception:
            # Any unexpected error in the loop is fatal for the demo target.
            log("uncaught exception in demo target loop")
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            return 1
        finally:
            self._stop_http()

        if crash_reason is not None:
            log(f"shutting down loop due to crash trigger: {crash_reason}")
            _crash(DEMO_CRASH_MESSAGE, why=crash_reason)
            return 1  # unreachable: _crash raises

        log(f"demo target stopped cleanly after {self.iterations} iterations")
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point: always exits non-zero (with traceback) on a triggered crash."""
    del argv  # configured entirely through environment variables
    try:
        return DemoTarget().run()
    except Exception:
        log("unhandled exception in demo target")
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    sys.exit(main())