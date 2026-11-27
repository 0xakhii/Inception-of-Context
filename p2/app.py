"""FastAPI Architect server for Part 2: hybrid retrieval and grounded Ollama RAG."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException

from p1.api import ArchitectRuntime, attach_p1_routes, build_runtime_from_env
from p2.ollama_client import OllamaClient
from p2.rag import RAGService
from p2.retriever import HybridRetriever
from p2.schemas import AskRequest, AskResponse, ContextRequest, ContextResponse


def attach_p2_routes(
    app: FastAPI,
    runtime: ArchitectRuntime,
    *,
    ollama_client: OllamaClient | None = None,
) -> None:
    """Attach Part 2 retrieval (/context) and grounded Q&A (/ask) routes onto app."""
    retriever = HybridRetriever(runtime.store)
    llm = ollama_client or OllamaClient(base_url=runtime.ollama_url)
    num_ctx = int(os.getenv("IOC_OLLAMA_NUM_CTX", "4096"))
    rag = RAGService(
        store=runtime.store,
        retriever=retriever,
        llm=llm,
        ask_model=runtime.ask_model,
        num_ctx=num_ctx,
    )

    app.state.retriever = retriever
    app.state.ollama = llm
    app.state.rag = rag

    @app.post("/context", response_model=ContextResponse)
    def post_context(req: ContextRequest) -> ContextResponse:
        chunks = retriever.retrieve(req.query, k=req.k)
        return ContextResponse(
            query=req.query,
            k=req.k,
            total_indexed=runtime.store.count(),
            chunks=chunks,
        )

    @app.post("/ask", response_model=AskResponse)
    def post_ask(req: AskRequest) -> AskResponse:
        try:
            result = rag.ask(req.query, k=req.k, session_id=req.session_id)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Local Ollama backend error at {runtime.ollama_url}: {exc}",
            ) from exc
        return AskResponse(**result)


def create_p2_app(
    *,
    stage: str | None = None,
    target_dir: Path | None = None,
    chroma_dir: Path | None = None,
    watch: bool = True,
    use_polling: bool | None = None,
    ollama_client: OllamaClient | None = None,
) -> FastAPI:
    """Create the FastAPI application for Part 2 sharing one ChromaDB client per process."""
    runtime = build_runtime_from_env(
        stage=stage or "p2",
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

    app = FastAPI(title="Inception-of-Context Architect (Part 2)", lifespan=lifespan)
    attach_p1_routes(app, runtime)
    attach_p2_routes(app, runtime, ollama_client=ollama_client)
    return app
