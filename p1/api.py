"""Reusable FastAPI server factory and Part 1 HTTP/SSE routes."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from p1.scanner import (
    is_excluded_rel_path,
    normalize_rel_path,
    scan_workspace,
    should_index_file,
)
from p1.store import IndexStore
from p1.watcher import EventHub, ProjectWatcher

WEB_DIR = Path(__file__).resolve().parent / "web"


@dataclass
class ArchitectRuntime:
    """Shared process-wide state holding the single Chroma store, watcher, and SSE hub."""

    stage: str
    target_root: Path
    chroma_dir: Path
    store: IndexStore
    event_hub: EventHub
    watcher: ProjectWatcher | None
    embed_model: str
    ask_model: str
    code_model: str
    ollama_url: str


def build_runtime_from_env(
    *,
    stage: str | None = None,
    target_dir: Path | None = None,
    chroma_dir: Path | None = None,
    watch: bool = True,
    use_polling: bool | None = None,
) -> ArchitectRuntime:
    """Construct an ArchitectRuntime using explicit overrides or environment defaults."""
    resolved_stage = stage or os.getenv("IOC_STAGE", "p1")
    resolved_target = Path(
        target_dir or os.getenv("IOC_TARGET_DIR", "/workspace")
    ).resolve()
    resolved_chroma = Path(
        chroma_dir or os.getenv("IOC_CHROMA_DIR", "/data/chroma")
    ).resolve()
    polling = (
        use_polling
        if use_polling is not None
        else os.getenv("IOC_WATCH_POLLING", "1") != "0"
    )

    hub = EventHub()
    store = IndexStore(chroma_dir=resolved_chroma)
    watcher = (
        ProjectWatcher(
            target_root=resolved_target,
            store=store,
            event_hub=hub,
            use_polling=polling,
        )
        if watch
        else None
    )

    return ArchitectRuntime(
        stage=resolved_stage,
        target_root=resolved_target,
        chroma_dir=resolved_chroma,
        store=store,
        event_hub=hub,
        watcher=watcher,
        embed_model=os.getenv("IOC_EMBED_MODEL", "all-MiniLM-L6-v2"),
        ask_model=os.getenv("IOC_ASK_MODEL", "qwen2.5:3b"),
        code_model=os.getenv("IOC_CODE_MODEL", "qwen2.5-coder:3b"),
        ollama_url=os.getenv("IOC_OLLAMA_URL", "http://ollama:11434"),
    )


def _count_lines(abs_path: Path) -> int:
    try:
        return len(abs_path.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeDecodeError):
        return 0


def attach_p1_routes(
    app: FastAPI,
    runtime: ArchitectRuntime,
    *,
    web_dir: Path = WEB_DIR,
) -> None:
    """Attach Part 1 index inspection, SSE activity, and dashboard routes to app."""
    app.state.ioc = runtime

    if web_dir.is_dir() and not any(
        getattr(route, "path", None) == "/static" for route in app.routes
    ):
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard_index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/status")
    def get_status() -> dict[str, Any]:
        counts = runtime.store.file_chunk_counts()
        return {
            "status": "ok",
            "stage": runtime.stage,
            "chunks_indexed": runtime.store.count(),
            "files_indexed": len(counts),
            "target_project": str(runtime.target_root),
            "chroma_path": str(runtime.chroma_dir),
            "embed_model": runtime.embed_model,
            "ask_model": runtime.ask_model,
            "code_model": runtime.code_model,
            "ollama_backend": runtime.ollama_url,
            "watcher_running": bool(runtime.watcher and runtime.watcher.is_running),
            "watcher_paused": bool(runtime.watcher and runtime.watcher.is_paused),
            "watcher_mode": (
                runtime.watcher.mode_label if runtime.watcher else "disabled"
            ),
            "revision": runtime.store.revision,
            "recent_events": runtime.event_hub.recent(30),
        }

    @app.get("/files")
    def get_files() -> dict[str, Any]:
        scanned = scan_workspace(
            runtime.target_root,
            exclude_paths=[runtime.chroma_dir],
        )
        counts = runtime.store.file_chunk_counts()
        items = [
            {
                "path": item.rel_path,
                "size_bytes": item.size_bytes,
                "line_count": _count_lines(item.abs_path),
                "chunk_count": counts.get(item.rel_path, 0),
            }
            for item in scanned
        ]
        return {
            "files": items,
            "total_files": len(items),
            "total_chunks": runtime.store.count(),
        }

    @app.get("/file")
    def get_file(path: str = Query(..., min_length=1)) -> dict[str, Any]:
        raw_path = path.strip()
        candidate_parts = Path(raw_path).parts
        if (
            not raw_path
            or Path(raw_path).is_absolute()
            or ".." in candidate_parts
            or "\\" in raw_path
        ):
            raise HTTPException(status_code=400, detail="Invalid relative file path")

        abs_file = runtime.target_root / raw_path
        if abs_file.is_symlink():
            raise HTTPException(status_code=400, detail="Symlinks are not allowed")
        if not abs_file.exists() or not abs_file.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {raw_path}")

        rel_path = normalize_rel_path(abs_file, runtime.target_root)
        if rel_path is None or is_excluded_rel_path(rel_path):
            raise HTTPException(status_code=404, detail=f"Excluded file: {raw_path}")
        if not should_index_file(
            abs_file,
            runtime.target_root,
            exclude_paths=[runtime.chroma_dir],
        ):
            raise HTTPException(status_code=400, detail=f"File is binary or unindexable: {rel_path}")

        content = abs_file.read_text(encoding="utf-8")
        chunks = runtime.store.get_file_chunks(rel_path)
        return {
            "path": rel_path,
            "size_bytes": abs_file.stat().st_size,
            "line_count": len(content.splitlines()),
            "content": content,
            "chunks": chunks,
        }

    @app.get("/chunks")
    def get_chunks(
        offset: int = Query(0, ge=0),
        # Widen the HTTP constraint and clamp in the handler so out-of-range requests are
        # served sensibly (capped at the page size) instead of failing with a 422.
        limit: int = Query(50, ge=1, le=10_000),
        file: str | None = Query(None),
        q: str | None = Query(None),
    ) -> dict[str, Any]:
        return runtime.store.list_chunks(
            offset=offset,
            limit=min(limit, 200),
            file_path=file or None,
            query_filter=q or None,
        )

    @app.get("/events")
    async def stream_events(request: Request) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            hello = json.dumps(
                {
                    "type": "connected",
                    "stage": runtime.stage,
                    "chunks_indexed": runtime.store.count(),
                }
            )
            yield f"event: connected\ndata: {hello}\n\n"
            async with runtime.event_hub.subscribe() as queue:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: index_event\ndata: {json.dumps(payload)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )


def create_p1_app(
    *,
    stage: str | None = None,
    target_dir: Path | None = None,
    chroma_dir: Path | None = None,
    watch: bool = True,
    use_polling: bool | None = None,
) -> FastAPI:
    """Create the FastAPI application for Part 1 (Indexing, Watcher & Dashboard)."""
    runtime = build_runtime_from_env(
        stage=stage or "p1",
        target_dir=target_dir,
        chroma_dir=chroma_dir,
        watch=watch,
        use_polling=use_polling,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        summary = runtime.store.sync_workspace(runtime.target_root)
        runtime.event_hub.publish(
            action="synced",
            file_path="*",
            added=summary.chunks_added,
            updated=summary.chunks_updated,
            relocated=summary.chunks_relocated,
            deleted=summary.chunks_deleted,
            total_chunks=summary.total_chunks,
            message=(
                f"Startup sync: {summary.files_scanned} files, "
                f"{summary.total_chunks} chunks indexed"
            ),
        )
        if runtime.watcher is not None:
            runtime.watcher.start()
        try:
            yield
        finally:
            if runtime.watcher is not None:
                runtime.watcher.stop()

    app = FastAPI(title="Inception-of-Context Architect (Part 1)", lifespan=lifespan)
    attach_p1_routes(app, runtime)
    return app
