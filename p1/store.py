"""Offline ONNX embedding and incremental persistent ChromaDB store for Part 1."""

from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from p1.chunker import CodeChunk, chunk_file
from p1.scanner import scan_workspace

_CLIENT_LOCK = threading.Lock()
_CLIENT_CACHE: dict[str, ClientAPI] = {}

_EMBEDDER_LOCK = threading.Lock()
_DEFAULT_EMBEDDER: ONNXMiniLM_L6_V2 | None = None


def get_default_embedder() -> ONNXMiniLM_L6_V2:
    """Return a process-wide singleton offline all-MiniLM-L6-v2 ONNX embedder."""
    global _DEFAULT_EMBEDDER
    with _EMBEDDER_LOCK:
        if _DEFAULT_EMBEDDER is None:
            _DEFAULT_EMBEDDER = ONNXMiniLM_L6_V2()
        return _DEFAULT_EMBEDDER


def get_shared_chroma_client(chroma_dir: Path) -> ClientAPI:
    """Return the single PersistentClient instance per process for chroma_dir."""
    resolved = Path(chroma_dir).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    key = str(resolved)
    with _CLIENT_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is None:
            client = chromadb.PersistentClient(
                path=key,
                settings=Settings(anonymized_telemetry=False),
            )
            _CLIENT_CACHE[key] = client
        return client


@dataclass(frozen=True)
class FileSyncResult:
    """Incremental chunk-level outcome of syncing or removing one file."""

    file_path: str
    added: int
    updated: int
    relocated: int
    deleted: int
    unchanged: int
    total_chunks: int

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.relocated or self.deleted)

    @property
    def embedded_count(self) -> int:
        return self.added + self.updated


@dataclass(frozen=True)
class WorkspaceSyncSummary:
    """Aggregated outcome of an incremental full-workspace reconciliation pass."""

    files_scanned: int
    files_removed: int
    chunks_added: int
    chunks_updated: int
    chunks_relocated: int
    chunks_deleted: int
    chunks_unchanged: int
    total_chunks: int


def _chunk_to_metadata(chunk: CodeChunk) -> dict[str, str | int]:
    return {
        "file_path": chunk.file_path,
        "symbol_name": chunk.symbol_name,
        "qualname": chunk.qualname,
        "symbol_type": chunk.symbol_type,
        "parent_class": chunk.parent_class,
        "signature": chunk.signature,
        "start_line": int(chunk.start_line),
        "end_line": int(chunk.end_line),
        "content_hash": chunk.content_hash,
        "raw_content": chunk.content,
    }


def _record_from_entry(
    chunk_id: str,
    meta: dict[str, Any],
    document: str = "",
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "file_path": str(meta.get("file_path", "")),
        "symbol_name": str(meta.get("symbol_name", "")),
        "qualname": str(meta.get("qualname", "")),
        "symbol_type": str(meta.get("symbol_type", "")),
        "parent_class": str(meta.get("parent_class", "")),
        "signature": str(meta.get("signature", "")),
        "start_line": int(meta.get("start_line", 0)),
        "end_line": int(meta.get("end_line", 0)),
        "content_hash": str(meta.get("content_hash", "")),
        "content": str(meta.get("raw_content", "")),
        "document": document,
    }


class IndexStore:
    """Thread-safe incremental ChromaDB vector store backed by content hashes."""

    def __init__(
        self,
        chroma_dir: Path,
        collection_name: str = "ioc_codebase",
        embedding_function: Any | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir).resolve()
        self.collection_name = collection_name
        self._client = get_shared_chroma_client(self.chroma_dir)
        self._ef = embedding_function or get_default_embedder()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._lock = threading.RLock()
        self._revision = 0

    @property
    def client(self) -> ClientAPI:
        return self._client

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def count(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def sync_file(self, abs_path: Path, rel_path: str) -> FileSyncResult:
        """Incrementally sync one file: embed only new/changed chunks and prune stale IDs."""
        with self._lock:
            try:
                chunks = chunk_file(abs_path, rel_path)
            except FileNotFoundError:
                return self.remove_file(rel_path)

            existing = self._collection.get(
                where={"file_path": rel_path},
                include=["metadatas"],
            )
            existing_ids: list[str] = existing.get("ids") or []
            existing_metas: list[dict[str, Any]] = existing.get("metadatas") or []
            existing_map = dict(zip(existing_ids, existing_metas))

            upsert_ids: list[str] = []
            upsert_docs: list[str] = []
            upsert_metas: list[dict[str, str | int]] = []
            relocate_ids: list[str] = []
            relocate_metas: list[dict[str, str | int]] = []

            added = 0
            updated = 0
            relocated = 0
            unchanged = 0

            for chunk in chunks:
                meta = _chunk_to_metadata(chunk)
                prev = existing_map.get(chunk.chunk_id)
                if prev is None:
                    upsert_ids.append(chunk.chunk_id)
                    upsert_docs.append(chunk.to_document())
                    upsert_metas.append(meta)
                    added += 1
                elif prev.get("content_hash") != chunk.content_hash:
                    upsert_ids.append(chunk.chunk_id)
                    upsert_docs.append(chunk.to_document())
                    upsert_metas.append(meta)
                    updated += 1
                elif (
                    int(prev.get("start_line", 0)),
                    int(prev.get("end_line", 0)),
                    str(prev.get("signature", "")),
                ) != (chunk.start_line, chunk.end_line, chunk.signature):
                    # Line numbers shifted above an unchanged chunk: update metadata without re-embedding.
                    relocate_ids.append(chunk.chunk_id)
                    relocate_metas.append(meta)
                    relocated += 1
                else:
                    unchanged += 1

            new_ids = {chunk.chunk_id for chunk in chunks}
            stale_ids = [cid for cid in existing_map if cid not in new_ids]

            if upsert_ids:
                self._collection.upsert(
                    ids=upsert_ids,
                    documents=upsert_docs,
                    metadatas=upsert_metas,
                )
            if relocate_ids:
                self._collection.update(
                    ids=relocate_ids,
                    metadatas=relocate_metas,
                )
            if stale_ids:
                self._collection.delete(ids=stale_ids)

            if added or updated or relocated or stale_ids:
                self._revision += 1

            return FileSyncResult(
                file_path=rel_path,
                added=added,
                updated=updated,
                relocated=relocated,
                deleted=len(stale_ids),
                unchanged=unchanged,
                total_chunks=int(self._collection.count()),
            )

    def remove_file(self, rel_path: str) -> FileSyncResult:
        """Delete all chunks belonging to a deleted or newly excluded file."""
        with self._lock:
            existing = self._collection.get(
                where={"file_path": rel_path},
                include=[],
            )
            existing_ids: list[str] = existing.get("ids") or []
            if existing_ids:
                self._collection.delete(ids=existing_ids)
                self._revision += 1
            return FileSyncResult(
                file_path=rel_path,
                added=0,
                updated=0,
                relocated=0,
                deleted=len(existing_ids),
                unchanged=0,
                total_chunks=int(self._collection.count()),
            )

    def sync_workspace(self, target_root: Path) -> WorkspaceSyncSummary:
        """Incrementally reconcile the entire target workspace and prune deleted files."""
        with self._lock:
            scanned = scan_workspace(target_root, exclude_paths=[self.chroma_dir])
            scanned_paths = {item.rel_path for item in scanned}

            added = 0
            updated = 0
            relocated = 0
            deleted = 0
            unchanged = 0

            for item in scanned:
                res = self.sync_file(item.abs_path, item.rel_path)
                added += res.added
                updated += res.updated
                relocated += res.relocated
                deleted += res.deleted
                unchanged += res.unchanged

            indexed_paths = set(self.file_chunk_counts().keys())
            stale_files = sorted(indexed_paths - scanned_paths)
            for rel_path in stale_files:
                res = self.remove_file(rel_path)
                deleted += res.deleted

            return WorkspaceSyncSummary(
                files_scanned=len(scanned),
                files_removed=len(stale_files),
                chunks_added=added,
                chunks_updated=updated,
                chunks_relocated=relocated,
                chunks_deleted=deleted,
                chunks_unchanged=unchanged,
                total_chunks=int(self._collection.count()),
            )

    def file_chunk_counts(self) -> dict[str, int]:
        """Return {rel_path: chunk_count} sorted by rel_path."""
        with self._lock:
            res = self._collection.get(include=["metadatas"])
            counts: dict[str, int] = {}
            for meta in res.get("metadatas") or []:
                fpath = str(meta.get("file_path", ""))
                if fpath:
                    counts[fpath] = counts.get(fpath, 0) + 1
            return dict(sorted(counts.items()))

    def get_file_chunks(self, rel_path: str) -> list[dict[str, Any]]:
        """Return all stored chunks for a single file sorted by start_line."""
        with self._lock:
            res = self._collection.get(
                where={"file_path": rel_path},
                include=["metadatas", "documents"],
            )
            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            docs = res.get("documents") or [""] * len(ids)
            items = [
                _record_from_entry(cid, meta, doc)
                for cid, meta, doc in zip(ids, metas, docs)
            ]
            items.sort(key=lambda item: (item["start_line"], item["end_line"], item["chunk_id"]))
            return items

    def get_all_records(self) -> list[dict[str, Any]]:
        """Return every stored chunk record sorted deterministically."""
        with self._lock:
            res = self._collection.get(include=["metadatas", "documents"])
            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            docs = res.get("documents") or [""] * len(ids)
            items = [
                _record_from_entry(cid, meta, doc)
                for cid, meta, doc in zip(ids, metas, docs)
            ]
            items.sort(key=lambda item: (item["file_path"], item["start_line"], item["chunk_id"]))
            return items

    def list_chunks(
        self,
        offset: int = 0,
        limit: int = 50,
        file_path: str | None = None,
        query_filter: str | None = None,
    ) -> dict[str, Any]:
        """Return paginated chunk records optionally filtered by file or text."""
        with self._lock:
            where = {"file_path": file_path} if file_path else None
            res = self._collection.get(where=where, include=["metadatas", "documents"])
            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            docs = res.get("documents") or [""] * len(ids)
            items = [
                _record_from_entry(cid, meta, doc)
                for cid, meta, doc in zip(ids, metas, docs)
            ]

            if query_filter:
                needle = query_filter.strip().lower()
                if needle:
                    items = [
                        item
                        for item in items
                        if needle in item["chunk_id"].lower()
                        or needle in item["qualname"].lower()
                        or needle in item["file_path"].lower()
                        or needle in item["content"].lower()
                    ]

            items.sort(key=lambda item: (item["file_path"], item["start_line"], item["chunk_id"]))
            total = len(items)
            safe_offset = max(0, offset)
            safe_limit = max(1, min(limit, 200))
            return {
                "total": total,
                "offset": safe_offset,
                "limit": safe_limit,
                "items": items[safe_offset : safe_offset + safe_limit],
            }

    def query_dense(self, query_text: str, n_results: int = 5) -> list[dict[str, Any]]:
        """Query ChromaDB by cosine similarity and return scored chunk records."""
        with self._lock:
            total = int(self._collection.count())
            if total == 0 or n_results <= 0 or not query_text.strip():
                return []
            k = min(total, n_results)
            res = self._collection.query(
                query_texts=[query_text],
                n_results=k,
                include=["metadatas", "documents", "distances"],
            )
            ids = (res.get("ids") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]

            hits: list[dict[str, Any]] = []
            for cid, meta, doc, dist in zip(ids, metas, docs, dists):
                record = _record_from_entry(cid, meta, doc)
                record["distance"] = round(float(dist), 4)
                record["similarity"] = round(1.0 - float(dist), 4)
                hits.append(record)
            return hits


def copy_seed_to_workspace(seed_dir: Path, target_dir: Path) -> None:
    """Helper used in tests or setup to copy a seed tree cleanly."""
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(seed_dir, target_dir)
