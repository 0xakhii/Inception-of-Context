"""FastAPI Architect server for Part 3: full RAG + autonomous patch loop."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException

from p1.api import ArchitectRuntime, attach_p1_routes, build_runtime_from_env
from p2.app import attach_p2_routes
from p2.ollama_client import OllamaClient
from p3.generator import PatchGenerator
from p3.loop import PatchLoopService
from p3.schemas import PatchRequest, PatchResponse


def attach_p3_routes(
    app: FastAPI,
    runtime: ArchitectRuntime,
    *,
    ollama_client: OllamaClient | None = None,
) -> None:
    """Attach Part 3 patch generation and validation loop route (POST /patch)."""
    llm = ollama_client or getattr(app.state, "ollama", None) or OllamaClient(base_url=runtime.ollama_url)
    retriever = app.state.retriever
    num_ctx = int(os.getenv("IOC_OLLAMA_NUM_CTX", "4096"))
    generator = PatchGenerator(
        target_root=runtime.target_root,
        store=runtime.store,
        retriever=retriever,
        llm=llm,
        code_model=runtime.code_model,
        num_ctx=num_ctx,
    )
    patch_loop = PatchLoopService(
        target_root=runtime.target_root,
        store=runtime.store,
        generator=generator,
        watcher=runtime.watcher,
        event_hub=runtime.event_hub,
    )
    app.state.patch_generator = generator
    app.state.patch_loop = patch_loop

    @app.post("/patch", response_model=PatchResponse)
    def post_patch(req: PatchRequest) -> PatchResponse:
        try:
            result = patch_loop.run(
                req.intent,
                k=req.k,
                max_attempts=req.max_attempts,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Local Ollama backend error at {runtime.ollama_url}: {exc}",
            ) from exc
        return PatchResponse(**result)


def create_p3_app(
    *,
    stage: str | None = None,
    target_dir: Path | None = None,
    chroma_dir: Path | None = None,
    watch: bool = True,
    use_polling: bool | None = None,
    ollama_client: OllamaClient | None = None,
) -> FastAPI:
    """Create the complete FastAPI application for Part 3 (Parts 1 + 2 + 3)."""
    runtime = build_runtime_from_env(
        stage=stage or "p3",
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

    app = FastAPI(title="Inception-of-Context Architect", lifespan=lifespan)
    attach_p1_routes(app, runtime)
    attach_p2_routes(app, runtime, ollama_client=ollama_client)
    attach_p3_routes(app, runtime, ollama_client=ollama_client)
    return app
