"""Hybrid dense cosine + in-memory BM25 code retriever backed by ChromaDB."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from p1.store import IndexStore

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "called",
        "class",
        "code",
        "codebase",
        "defined",
        "does",
        "exist",
        "exists",
        "explain",
        "file",
        "files",
        "for",
        "from",
        "function",
        "functions",
        "have",
        "how",
        "in",
        "is",
        "it",
        "list",
        "method",
        "methods",
        "named",
        "of",
        "on",
        "or",
        "project",
        "return",
        "returns",
        "show",
        "symbol",
        "symbols",
        "that",
        "the",
        "there",
        "this",
        "to",
        "used",
        "what",
        "where",
        "which",
        "with",
        "work",
        "works",
    }
)


def tokenize_code(text: str) -> list[str]:
    """Tokenize source code or natural-language queries preserving identifiers and sub-tokens."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        cleaned = raw.strip(".:/-")
        if not cleaned:
            continue
        low = cleaned.lower()
        tokens.append(low)

        parts = [p for p in re.split(r"[./:_-]+", cleaned) if p]
        for part in parts:
            part_low = part.lower()
            if part_low != low:
                tokens.append(part_low)
            camel_split = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", part).lower().split()
            if len(camel_split) > 1:
                tokens.extend(camel_split)
    return tokens


def _extract_query_identifiers(query: str) -> list[str]:
    """Extract candidate code identifiers from a user query for exact-match boosting."""
    idents: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", query):
        cleaned = raw.strip(".")
        low = cleaned.lower()
        if len(cleaned) < 2 or low in _STOP_WORDS or low in seen:
            continue
        seen.add(low)
        idents.append(cleaned)
    return idents


def _looks_like_code_ident(token: str) -> bool:
    return "_" in token or "." in token or any(ch.isupper() for ch in token[1:])


class HybridRetriever:
    """Combines ChromaDB cosine similarity with cached in-memory BM25 re-ranking."""

    def __init__(self, store: IndexStore) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._cached_revision = -1
        self._records: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self._bm25: BM25Okapi | None = None
        self._known_symbols: set[str] = set()

    def _ensure_bm25_synced(self) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], BM25Okapi | None, set[str]]:
        with self._lock:
            rev = self.store.revision
            if rev == self._cached_revision and self._records is not None:
                return self._records, self._by_id, self._bm25, self._known_symbols

            records = self.store.get_all_records()
            by_id = {rec["chunk_id"]: rec for rec in records}
            known_syms = {
                rec["symbol_name"].lower()
                for rec in records
                if rec["symbol_name"] and not rec["symbol_name"].startswith("<")
            } | {
                rec["qualname"].lower()
                for rec in records
                if rec["qualname"] and not rec["qualname"].startswith("<")
            }

            if records:
                corpus = [
                    tokenize_code(rec.get("document") or rec.get("content", ""))
                    for rec in records
                ]
                bm25 = BM25Okapi(corpus)
            else:
                bm25 = None

            self._records = records
            self._by_id = by_id
            self._bm25 = bm25
            self._known_symbols = known_syms
            self._cached_revision = rev
            return records, by_id, bm25, known_syms

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Return top-k chunks fused from dense cosine search, BM25, and symbol/file boosts."""
        if k <= 0 or not query.strip():
            return []

        records, by_id, bm25, known_symbols = self._ensure_bm25_synced()
        total = len(records)
        if total == 0:
            return []

        # 1. Dense cosine retrieval from canonical ChromaDB store.
        dense_pool_k = min(total, max(k * 4, 50))
        dense_hits = self.store.query_dense(query, n_results=dense_pool_k)
        dense_sims = {hit["chunk_id"]: max(0.0, float(hit["similarity"])) for hit in dense_hits}

        # 2. In-memory BM25 scoring over current Chroma documents.
        query_tokens = tokenize_code(query)
        bm25_norm_by_id: dict[str, float] = {}
        lexical_ids: list[str] = []
        if bm25 is not None and query_tokens:
            raw_scores = [max(0.0, float(score)) for score in bm25.get_scores(query_tokens)]
            max_bm25 = max(raw_scores, default=0.0)
            scored_pairs = []
            for rec, raw in zip(records, raw_scores):
                norm = (raw / max_bm25) if max_bm25 > 0.0 else 0.0
                cid = rec["chunk_id"]
                bm25_norm_by_id[cid] = norm
                if norm > 0.0:
                    scored_pairs.append((norm, cid))
            scored_pairs.sort(key=lambda item: item[0], reverse=True)
            lexical_ids = [cid for _, cid in scored_pairs[: min(total, max(k * 4, 25))]]

        # 3. Collect candidate pool (dense + lexical + exact symbol/file matches).
        query_lower = query.lower()
        query_idents = _extract_query_identifiers(query)
        code_idents = [
            ident
            for ident in query_idents
            if _looks_like_code_ident(ident) or ident.lower() in known_symbols
        ]

        candidate_ids: set[str] = set(dense_sims.keys()) | set(lexical_ids)
        for rec in records:
            cid = rec["chunk_id"]
            fpath_low = rec["file_path"].lower()
            basename_low = Path(fpath_low).name
            if fpath_low in query_lower or basename_low in query_lower:
                candidate_ids.add(cid)
                continue
            for ident in code_idents:
                if re.search(rf"\b{re.escape(ident)}\b", rec["content"]):
                    candidate_ids.add(cid)
                    break

        # 4. Score and rank candidates.
        ranked: list[dict[str, Any]] = []
        for cid in candidate_ids:
            rec = by_id.get(cid)
            if rec is None:
                continue
            dense_sim = dense_sims.get(cid, 0.0)
            bm25_score = bm25_norm_by_id.get(cid, 0.0)

            boost = 0.0
            sym_low = rec["symbol_name"].lower()
            qual_low = rec["qualname"].lower()
            fpath_low = rec["file_path"].lower()
            basename_low = Path(fpath_low).name

            if any(ident.lower() in (sym_low, qual_low) for ident in query_idents):
                boost += 0.22
            elif any(re.search(rf"\b{re.escape(ident)}\b", rec["content"]) for ident in code_idents):
                boost += 0.14

            if fpath_low in query_lower or basename_low in query_lower:
                boost += 0.18

            fused = round(0.55 * dense_sim + 0.45 * bm25_score + boost, 4)
            enriched = dict(rec)
            enriched["similarity"] = round(dense_sim, 4)
            enriched["bm25_score"] = round(bm25_score, 4)
            enriched["score"] = fused
            ranked.append(enriched)

        ranked.sort(
            key=lambda item: (
                -item["score"],
                -item["similarity"],
                -item["bm25_score"],
                item["file_path"],
                item["start_line"],
            )
        )
        return ranked[:k]
