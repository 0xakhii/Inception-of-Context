"""Grounded Retrieval-Augmented Generation (RAG) orchestration for Part 2."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path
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


# Matches "function/method/class ... called/named X" phrasing in prose answers, which is
# the shape a 3B model uses when it invents a symbol without backticks.
_CLAIMED_SYMBOL_RE = re.compile(
    r"\b(?:function|method|class|helper|symbol|constructor|route)\s+"
    r"(?:called|named)?\s*[`\"']?([A-Za-z_][A-Za-z0-9_]*)[`\"']?",
    re.IGNORECASE,
)

# Words that can follow a keyword but are not symbol names ("the function returns ...").
_CODE_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]*)\b")
_QUOTED_TOKEN_RE = re.compile(r"[`\"']([A-Za-z_][A-Za-z0-9_.]*)[`\"']")
_DEF_CLASS_RE = re.compile(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
# "contains/has/includes/defines/provides/exposes/implements <Name>" prose claims.
_CLAIM_VERB_RE = re.compile(
    r"\b(?:contains?|contain|has|includes?|include|defines?|define|provides?|provide|"
    r"exposes?|expose|implements?|implement|inherits?|inherit|introduces?|introduce|"
    r"adds?|add)\s+[`\"']?([A-Za-z_][A-Za-z0-9_.]*)[`\"']?",
    re.IGNORECASE,
)
# Multi-part PascalCase identifiers (NoteService, MagicFake) that are not ordinary prose.
_PASCAL_CAMEL_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")


def _looks_like_identifier(token: str) -> bool:
    """True for code-shaped tokens: snake_case, dotted paths, or camelCase/PascalCase."""
    if "_" in token or "." in token:
        return True
    return re.search(r"[a-z][A-Z]", token) is not None


# Ordinary English words that follow a claim verb or start a sentence and must not be
# mistaken for symbol names. Only used to filter bare capitalized prose tokens.
_PROSE_WORDS = frozenset(
    """
    there this that these those the a an it its one only all any some such other another
    same also just very more most less few both either neither each every several many
    much new old first last next previous following below above shown given mentioned
    listed included defined defines contains contain has have includes include provides
    provide exposes expose implements implement inherits inherit introduces introduce
    adds add returns return takes accepts handles reads writes receives given input
    output data value values method methods function functions class classes module
    modules file files line lines number numbers name names code source index repository
    project python entry point section sections part parts piece pieces thing things
    item items entry entries symbol symbols variable variables constant constants field
    fields attribute attributes parameter parameters argument arguments property
    properties api endpoint routes route handler handlers model models schema schemas
    table tables record records list dict set tuple string integer boolean none true
    false self cls print len range enumerate sorted import from as def class is are was
    were be been being of in on for to and or but if then else when where why how what
    who which whose whom does do did not no yes can could will would should may might
    must had the a an
    """.split()
)


def _is_prose_word(token: str) -> bool:
    """True for ordinary English function/argument words, not symbol names."""
    return token.lower() in _PROSE_WORDS


def _answer_symbol_candidates(answer: str) -> list[str]:
    """Extract plausible symbol references from a free-form answer.

    Catches backticked/quoted names, ``def``/``class`` declarations, prose
    "a function called foo" claims, ``contains/has/defines <Name>`` sentences,
    and bare snake_case/dotted/camelCase tokens. Ordinary English prose words
    are filtered so correct answers pass through unchanged.
    """
    raw: list[str] = []
    raw.extend(m.group(1) for m in _QUOTED_TOKEN_RE.finditer(answer))
    raw.extend(m.group(1) for m in _DEF_CLASS_RE.finditer(answer))
    raw.extend(m.group(1) for m in _CLAIMED_SYMBOL_RE.finditer(answer))
    raw.extend(m.group(1) for m in _PASCAL_CAMEL_RE.finditer(answer))
    # Code-shaped tokens only: snake_case, dotted paths, or camelCase.
    raw.extend(m.group(1) for m in _CODE_TOKEN_RE.finditer(answer) if _looks_like_identifier(m.group(1)))

    # Claim-verb captures ("contains Phantom") may be a bare capitalized name; keep it
    # only if it is not ordinary prose.
    for m in _CLAIM_VERB_RE.finditer(answer):
        token = m.group(1).strip(".,;:!?()[]{}`\"'")
        if token and not _is_prose_word(token):
            raw.append(token)

    candidates: list[str] = []
    seen: set[str] = set()
    for token in raw:
        cleaned = token.strip(".,;:!?()[]{}`\"'")
        if not cleaned or len(cleaned) < 2:
            continue
        low = cleaned.lower()
        if low in _PROSE_WORDS or _is_prose_word(cleaned):
            continue
        if not _looks_like_identifier(cleaned) and not cleaned[:1].isupper():
            continue
        if low not in seen:
            seen.add(low)
            candidates.append(cleaned)
    return candidates


def _contains_unverified_inventory_symbol(
    answer: str,
    facts: ResolvedFacts,
    store: IndexStore,
) -> bool:
    """Detect if a 3B model hallucinated a symbol name on a file inventory question.

    The allow-list is the whole index (every symbol, qualname, and file path), not just
    the mentioned file: the requirement is never to surface a name that is absent from
    the index. Inventory scope is enforced by the facts block and by replacing the
    answer with the verified per-file inventory when any invented name is found.
    """
    if not (facts.is_inventory_query and facts.file_inventories):
        return False

    allowed: set[str] = {
        "str", "int", "bool", "list", "dict", "set", "tuple", "None",
        "self", "cls", "print", "len", "range", "enumerate", "sorted",
        "return", "def", "class", "import", "from", "as", "True", "False",
    }
    file_texts: list[str] = []

    # Every symbol, file, and chunk in the index counts as known.
    for rec in store.get_all_records():
        allowed.add(rec["symbol_name"])
        allowed.add(rec["qualname"])
        allowed.add(rec["file_path"])
        allowed.add(Path(rec["file_path"]).name)
        if rec["symbol_type"] in ("class", "method", "function") and not rec["symbol_name"].startswith("<"):
            allowed.add(rec["symbol_name"].split(".")[-1])
        if rec.get("document"):
            file_texts.append(rec["document"])

    for fpath, syms in facts.file_inventories.items():
        allowed.add(fpath)
        allowed.add(Path(fpath).name)
        for chunk in store.get_file_chunks(fpath):
            file_texts.append(chunk["content"])
        for sym in syms:
            allowed.add(sym["symbol_name"])
            allowed.add(sym["qualname"])
            if sym["parent_class"]:
                allowed.add(sym["parent_class"])

    combined_source = "\n".join(file_texts)
    for token in _answer_symbol_candidates(answer):
        if token in allowed:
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
