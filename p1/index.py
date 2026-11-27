"""CLI entry point for Part 1: one-shot indexing, incremental watching, and dashboard."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

import uvicorn

from p1.api import create_p1_app
from p1.store import IndexStore
from p1.watcher import EventHub, ProjectWatcher


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m p1.index",
        description="Index a target directory into ChromaDB using logical AST/config chunks.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=os.getenv("IOC_TARGET_DIR", "/workspace"),
        help="Target codebase directory to index (default: $IOC_TARGET_DIR or /workspace).",
    )
    parser.add_argument(
        "--chroma-dir",
        default=None,
        help="Persistent ChromaDB directory (default: $IOC_CHROMA_DIR or <target>/.chroma).",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep watching filesystem changes incrementally after initial sync.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the FastAPI Part 1 dashboard server (Overview, Files, ChromaDB Explorer).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host when --serve is enabled (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port when --serve is enabled (default: 8000).",
    )
    parser.add_argument(
        "--no-polling",
        action="store_true",
        help="Prefer native filesystem events instead of polling fallback.",
    )
    return parser.parse_args(argv)


def _resolve_chroma_dir(target: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    env_chroma = os.getenv("IOC_CHROMA_DIR")
    if env_chroma:
        return Path(env_chroma).resolve()
    return (target / ".chroma").resolve()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.target).resolve()
    if not target.is_dir():
        print(f"Error: target directory does not exist: {target}", file=sys.stderr)
        return 1

    chroma_dir = _resolve_chroma_dir(target, args.chroma_dir)
    use_polling = (os.getenv("IOC_WATCH_POLLING", "1") != "0") and (not args.no_polling)

    if args.serve:
        app = create_p1_app(
            stage="p1",
            target_dir=target,
            chroma_dir=chroma_dir,
            watch=args.watch,
            use_polling=use_polling,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    store = IndexStore(chroma_dir=chroma_dir)
    summary = store.sync_workspace(target)
    print(
        f"[p1] Indexed {summary.files_scanned} file(s) -> {summary.total_chunks} total chunk(s) "
        f"(+{summary.chunks_added} added, ~{summary.chunks_updated} updated, "
        f"↕{summary.chunks_relocated} relocated, -{summary.chunks_deleted} deleted, "
        f"{summary.chunks_unchanged} unchanged)"
    )

    if not args.watch:
        return 0

    hub = EventHub()
    watcher = ProjectWatcher(
        target_root=target,
        store=store,
        event_hub=hub,
        use_polling=use_polling,
    )
    stop_flag = False

    def _handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    last_seen_id = 0
    watcher.start()
    print(f"[p1] Watching {target} ({watcher.mode_label})... Press Ctrl+C to stop.")
    try:
        while not stop_flag:
            events = list(reversed(hub.recent(20)))
            for ev in events:
                if ev["event_id"] > last_seen_id:
                    last_seen_id = ev["event_id"]
                    print(f"[{ev['timestamp']}] {ev['message']} (total={ev['total_chunks']})")
            time.sleep(0.25)
    finally:
        watcher.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
