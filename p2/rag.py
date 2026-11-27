"""Grounded Retrieval-Augmented Generation (RAG) orchestration for Part 2."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import deque
from typing import Any

from p1.store import IndexStore
from p2.facts import (
    ResolvedFacts,
    build_deterministic_guard_answer,
    format_file_inventory_summary,
    resolve_index_facts,
)
from p2.ollama_client import OllamaClient
from p2.retriever import HybridRetriever

_SYSTEM_PROMPT = (
    "You are Architect, a strictly truthful local code assistant.\n"
    "Rules:\n"
    "1. Answer ONLY from [VERIFIED INDEX FACTS] and [RETRIEVED CODE CHUNKS].\n"
    "2. Never invent, guess, or assume any file, class, method, function, or parameter that is not shown.\n"
    "3. If [VERIFIED INDEX FACTS] says a file or symbol is absent, state clearly that it does not exist.\n"
    "4. Cite exact file paths and line numbers (e.g., notes/service.py:31) when explaining code."
)

_MENTIONED_CODE_IDENT_RE = re.compile(
    r"`([A-Za-z_][A-Za-z0-9_.]*)(?:\([^`]*\))?`"
    r"|\bdef\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"|\b([A-Za-z_][A-Za-z0-9_.]*)\(\)"
)


def _format_context_chunks(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "(no chunks retrieved)"
    blocks: list[str] = []
    for idx, c in enumerate(chunks, start=1):
        blocks.append(
            f"--- Chunk {idx} | {c['file_path']}:L{c['start_line']}-{c['end_line']} "
            f"| {c['symbol_type']} {c['qualname']} (score={c['score']}) ---\n{c['content']}"
        )
    return "\n\n".join(blocks)


def _contains_unverified_inventory_symbol(
    answer: str,
    facts: ResolvedFacts,
    store: IndexStore,
) -> bool:
    """Detect if a 3B model hallucinated a symbol name on a file inventory question."""
    if not (facts.is_inventory_query and facts.file_inventories):
        return False

    allowed: set[str] = {"str", "int", "bool", "list", "dict", "set", "tuple", "None", "self", "print", "len"}
    file_texts: list[str] = []
    for fpath, syms in facts.file_inventories.items():
        allowed.add(fpath)
        allowed.add(fpath.rsplit("/", 1)[-1])
        for chunk in store.get_file_chunks(fpath):
            file_texts.append(chunk["content"])
        for sym in syms:
            allowed.add(sym["symbol_name"])
            allowed.add(sym["qualname"])
            if sym["parent_class"]:
                allowed.add(sym["parent_class"])

    combined_source = "\n".join(file_texts)
    for m in _MENTIONED_CODE_IDENT_RE.finditer(answer):
        token = next((g for g in m.groups() if g), None)
        if not token or token in allowed:
            continue
        if re.search(rf"\b{re.escape(token)}\b", combined_source):
            continue
        return True
    return False


class RAGService:
    """Executes retrieve -> pre-resolve symbol facts -> local Ollama grounded Q&A."""

    def __init__(
        self,
        store: IndexStore,
        retriever: HybridRetriever,
        llm: OllamaClient,
        *,
        ask_model: str = "qwen2.5:3b",
        num_ctx: int = 4096,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.ask_model = ask_model
        self.num_ctx = num_ctx
        self._lock = threading.Lock()
        self._sessions: dict[str, deque[tuple[str, str]]] = {}

    def _get_history(self, session_id: str) -> list[dict[str, str]]:
        with self._lock:
            turns = list(self._sessions.get(session_id, ()))
        msgs: list[dict[str, str]] = []
        for user_q, assistant_a in turns:
            msgs.append({"role": "user", "content": user_q})
            msgs.append({"role": "assistant", "content": assistant_a})
        return msgs

    def _record_turn(self, session_id: str, query: str, answer: str) -> None:
        with self._lock:
            buf = self._sessions.setdefault(session_id, deque(maxlen=2))
            buf.append((query, answer))

    def ask(
        self,
        query: str,
        *,
        k: int = 5,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        sid = (session_id or uuid.uuid4().hex[:8]).strip() or uuid.uuid4().hex[:8]

        facts = resolve_index_facts(query, self.store)
        sources = self.retriever.retrieve(query, k=k)

        # If asking about symbols in specific file(s), ensure chunks from that file are surfaced.
        if facts.is_inventory_query and facts.mentioned_files:
            seen_ids = {s["chunk_id"] for s in sources}
            for fpath in facts.mentioned_files:
                for chunk in self.store.get_file_chunks(fpath):
                    if chunk["chunk_id"] not in seen_ids and len(sources) < max(k, 8):
                        enriched = dict(chunk)
                        enriched.setdefault("similarity", 1.0)
                        enriched.setdefault("bm25_score", 1.0)
                        enriched.setdefault("score", 1.0)
                        sources.append(enriched)
                        seen_ids.add(chunk["chunk_id"])

        guard_answer = build_deterministic_guard_answer(query, facts)
        if guard_answer is not None:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            self._record_turn(sid, query, guard_answer)
            return {
                "query": query,
                "k": k,
                "session_id": sid,
                "answer": guard_answer,
                "sources": sources,
                "facts": facts.to_dict(),
                "model": self.ask_model,
                "latency_ms": latency_ms,
            }

        user_prompt = (
            f"[VERIFIED INDEX FACTS]\n{facts.to_prompt_block()}\n\n"
            f"[RETRIEVED CODE CHUNKS]\n{_format_context_chunks(sources)}\n\n"
            f"QUESTION: {query}"
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            *self._get_history(sid),
            {"role": "user", "content": user_prompt},
        ]

        answer = self.llm.chat(
            self.ask_model,
            messages,
            temperature=0.0,
            num_ctx=self.num_ctx,
        )

        if _contains_unverified_inventory_symbol(answer, facts, self.store):
            answer = format_file_inventory_summary(facts)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        self._record_turn(sid, query, answer)
        return {
            "query": query,
            "k": k,
            "session_id": sid,
            "answer": answer,
            "sources": sources,
            "facts": facts.to_dict(),
            "model": self.ask_model,
            "latency_ms": latency_ms,
        }
