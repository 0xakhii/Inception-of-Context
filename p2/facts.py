"""Deterministic symbol and file fact pre-resolver (Part 2 anti-hallucination gate)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p1.store import IndexStore

_FILE_MENTION_RE = re.compile(
    r"\b([A-Za-z0-9_./-]+\.(?:py|yml|yaml|md|json|toml|ini|cfg|js|jsx|ts|tsx|go|rs|sh))\b"
)
_BACKTICK_OR_QUOTE_RE = re.compile(r"[`\"']([A-Za-z_][A-Za-z0-9_.]*)[`\"']")
_EXPLICIT_SYMBOL_PATTERNS = (
    re.compile(
        r"\b(?:function|method|class|helper|symbol|def|route)\s+"
        r"(?:called|named)\s+[`\"']?([A-Za-z_][A-Za-z0-9_.]*)[`\"']?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is\s+there|does)\s+(?:a|an|any)?\s*(?:function|method|class|helper|symbol)?\s*"
        r"[`\"']?([A-Za-z_][A-Za-z0-9_.]*)[`\"']?\s+(?:exist|defined)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:where\s+is|find|locate)\s+[`\"']?([A-Za-z_][A-Za-z0-9_.]*)[`\"']?\s*"
        r"(?:defined|used|called|located|implemented)?\b",
        re.IGNORECASE,
    ),
)
_EXISTENCE_CUE_RE = re.compile(
    r"\b(is\s+there|does\s+.+\s+exist|exist\s+in|have\s+a\s+(?:function|method|class)|"
    r"called|named|defined\s+anywhere)\b",
    re.IGNORECASE,
)
_INVENTORY_CUE_RE = re.compile(
    r"\b(what\s+(?:functions|methods|classes|symbols)|"
    r"list\s+(?:all\s+)?(?:the\s+)?(?:functions|methods|classes|symbols)|"
    r"which\s+(?:functions|methods|classes|symbols)\s+exist)\b",
    re.IGNORECASE,
)

_NON_SYMBOL_WORDS = frozenset(
    {
        "a",
        "all",
        "an",
        "and",
        "any",
        "anywhere",
        "are",
        "called",
        "class",
        "classes",
        "code",
        "codebase",
        "def",
        "defined",
        "describe",
        "do",
        "does",
        "exist",
        "exists",
        "explain",
        "file",
        "files",
        "find",
        "for",
        "from",
        "function",
        "functions",
        "have",
        "helper",
        "how",
        "in",
        "index",
        "is",
        "it",
        "list",
        "locate",
        "method",
        "methods",
        "named",
        "no",
        "not",
        "of",
        "on",
        "or",
        "project",
        "python",
        "repo",
        "repository",
        "route",
        "show",
        "symbol",
        "symbols",
        "tell",
        "the",
        "there",
        "this",
        "to",
        "used",
        "what",
        "where",
        "which",
        "who",
        "why",
        "work",
        "works",
    }
)


@dataclass(frozen=True)
class ResolvedFacts:
    """Authoritative symbol and file facts derived straight from the Chroma index."""

    indexed_files: list[str]
    mentioned_files: list[str]
    missing_files: list[str]
    file_inventories: dict[str, list[dict[str, Any]]]
    verified_symbols: dict[str, list[dict[str, Any]]]
    referenced_symbols: dict[str, list[str]]
    absent_symbols: list[str]
    explicit_targets: list[str]
    is_existence_query: bool
    is_inventory_query: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "indexed_files": self.indexed_files,
            "mentioned_files": self.mentioned_files,
            "missing_files": self.missing_files,
            "file_inventories": self.file_inventories,
            "verified_symbols": self.verified_symbols,
            "referenced_symbols": self.referenced_symbols,
            "absent_symbols": self.absent_symbols,
            "explicit_targets": self.explicit_targets,
            "is_existence_query": self.is_existence_query,
            "is_inventory_query": self.is_inventory_query,
        }

    def to_prompt_block(self) -> str:
        lines = [
            f"Indexed files ({len(self.indexed_files)}): {', '.join(self.indexed_files) or '(none)'}"
        ]
        if self.missing_files:
            lines.append(
                "Files mentioned in question that DO NOT EXIST in index: "
                + ", ".join(self.missing_files)
            )
        if self.file_inventories:
            lines.append("Verified symbols defined in mentioned/relevant files:")
            for fpath, syms in self.file_inventories.items():
                if not syms:
                    lines.append(f"  - {fpath}: (no classes or functions defined)")
                    continue
                rendered = ", ".join(
                    f"{s['qualname']} ({s['symbol_type']}, L{s['start_line']}-{s['end_line']})"
                    for s in syms
                )
                lines.append(f"  - {fpath}: {rendered}")

        if self.verified_symbols:
            lines.append("Verified symbol definitions found in index:")
            for sym, locs in self.verified_symbols.items():
                loc_str = "; ".join(
                    f"{loc['file_path']}:L{loc['start_line']}-{loc['end_line']} ({loc['symbol_type']})"
                    for loc in locs
                )
                lines.append(f"  - {sym}: DEFINED at {loc_str}")

        if self.referenced_symbols:
            lines.append("Exact text references found in codebase:")
            for sym, refs in self.referenced_symbols.items():
                lines.append(f"  - {sym}: referenced in {', '.join(refs)}")

        if self.absent_symbols:
            lines.append(
                "VERIFIED ABSENT FROM INDEX (these symbols DO NOT EXIST anywhere in the codebase): "
                + ", ".join(self.absent_symbols)
            )
        return "\n".join(lines)


def _extract_candidate_symbols(
    query: str,
    mentioned_raw_files: set[str],
) -> tuple[list[str], list[str]]:
    """Return (all_candidates, explicit_target_candidates) extracted from query."""
    explicit: list[str] = []
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(token: str, *, is_explicit: bool = False) -> None:
        cleaned = token.strip(".,;:?!()[]{}`\"'")
        low = cleaned.lower()
        if (
            not cleaned
            or len(cleaned) < 2
            or low in _NON_SYMBOL_WORDS
            or low in mentioned_raw_files
        ):
            return
        if is_explicit and cleaned not in explicit:
            explicit.append(cleaned)
        if low not in seen:
            seen.add(low)
            candidates.append(cleaned)

    for pattern in _EXPLICIT_SYMBOL_PATTERNS:
        for match in pattern.finditer(query):
            _add(match.group(1), is_explicit=True)

    for match in _BACKTICK_OR_QUOTE_RE.finditer(query):
        _add(match.group(1), is_explicit=True)

    # Catch code-shaped identifiers (snake_case, camelCase, dotted NoteService.search).
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_.]*)\b", query):
        tok = match.group(1)
        if "_" in tok or "." in tok or any(ch.isupper() for ch in tok[1:]) or tok[0].isupper():
            _add(tok, is_explicit=False)

    return candidates, explicit


def resolve_index_facts(query: str, store: IndexStore) -> ResolvedFacts:
    """Resolve exact file inventories and symbol existence facts from IndexStore."""
    records = store.get_all_records()
    indexed_files = sorted({rec["file_path"] for rec in records})

    # Map file mentions to canonical relative paths or missing files.
    mentioned_raw = {m.group(1) for m in _FILE_MENTION_RE.finditer(query)}
    mentioned_files: list[str] = []
    missing_files: list[str] = []

    for raw in sorted(mentioned_raw):
        raw_low = raw.lower()
        exact = [f for f in indexed_files if f.lower() == raw_low]
        by_base = [f for f in indexed_files if Path(f).name.lower() == Path(raw_low).name]
        matches = exact or by_base
        if matches:
            for m in matches:
                if m not in mentioned_files:
                    mentioned_files.append(m)
        else:
            missing_files.append(raw)

    # Build authoritative AST symbol inventory per file.
    symbols_by_file: dict[str, list[dict[str, Any]]] = {f: [] for f in indexed_files}
    symbol_lookup: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec["symbol_type"] not in ("class", "method", "function"):
            continue
        if rec["symbol_name"].startswith("<") or ".<body>" in rec["qualname"]:
            continue
        entry = {
            "symbol_name": rec["symbol_name"],
            "qualname": rec["qualname"],
            "symbol_type": rec["symbol_type"],
            "parent_class": rec["parent_class"],
            "signature": rec["signature"],
            "start_line": rec["start_line"],
            "end_line": rec["end_line"],
            "file_path": rec["file_path"],
        }
        symbols_by_file.setdefault(rec["file_path"], []).append(entry)
        for key in (rec["symbol_name"].lower(), rec["qualname"].lower()):
            symbol_lookup.setdefault(key, []).append(entry)

    is_existence = bool(_EXISTENCE_CUE_RE.search(query))
    is_inventory = bool(_INVENTORY_CUE_RE.search(query))

    file_inventories: dict[str, list[dict[str, Any]]] = {}
    for fpath in mentioned_files:
        file_inventories[fpath] = symbols_by_file.get(fpath, [])
    if is_inventory and not mentioned_files and not missing_files:
        file_inventories = {f: symbols_by_file.get(f, []) for f in indexed_files}

    raw_file_lows = {m.lower() for m in mentioned_raw}
    candidates, explicit_targets = _extract_candidate_symbols(query, raw_file_lows)

    verified_symbols: dict[str, list[dict[str, Any]]] = {}
    referenced_symbols: dict[str, list[str]] = {}
    absent_symbols: list[str] = []

    for sym in candidates:
        sym_low = sym.lower()
        defined = symbol_lookup.get(sym_low)
        if defined:
            verified_symbols[sym] = defined

        # Check verbatim occurrences inside chunk contents (catches call sites & imports).
        refs: list[str] = []
        pattern = re.compile(rf"\b{re.escape(sym)}\b")
        for rec in records:
            if pattern.search(rec["content"]):
                ref_tag = f"{rec['file_path']}:L{rec['start_line']}-{rec['end_line']}"
                if ref_tag not in refs:
                    refs.append(ref_tag)
        if refs:
            referenced_symbols[sym] = refs

        if not defined and not refs:
            absent_symbols.append(sym)

    return ResolvedFacts(
        indexed_files=indexed_files,
        mentioned_files=mentioned_files,
        missing_files=missing_files,
        file_inventories=file_inventories,
        verified_symbols=verified_symbols,
        referenced_symbols=referenced_symbols,
        absent_symbols=absent_symbols,
        explicit_targets=explicit_targets,
        is_existence_query=is_existence,
        is_inventory_query=is_inventory,
    )


def format_file_inventory_summary(facts: ResolvedFacts) -> str:
    """Render an exact, hallucination-free inventory answer for mentioned files."""
    if not facts.file_inventories:
        return "No matching files exist in the indexed codebase."
    parts: list[str] = []
    for fpath, syms in facts.file_inventories.items():
        if not syms:
            parts.append(f"`{fpath}` contains no classes, methods, or functions.")
            continue
        bullets = "\n".join(
            f"- `{s['qualname']}` ({s['symbol_type']}, lines {s['start_line']}-{s['end_line']}): `{s['signature']}`"
            for s in syms
        )
        parts.append(f"Symbols defined in `{fpath}`:\n{bullets}")
    return "\n\n".join(parts)


def build_deterministic_guard_answer(query: str, facts: ResolvedFacts) -> str | None:
    """Short-circuit pure missing-file or absent-symbol existence traps before LLM generation."""
    if facts.missing_files and not facts.mentioned_files:
        missing = ", ".join(f"`{f}`" for f in facts.missing_files)
        available = ", ".join(f"`{f}`" for f in facts.indexed_files) or "(none)"
        return (
            f"No — {missing} does not exist in the indexed codebase.\n\n"
            f"Indexed files currently present: {available}."
        )

    if facts.is_existence_query and facts.absent_symbols:
        absent_explicit = [s for s in facts.explicit_targets if s in facts.absent_symbols]
        target_absent = absent_explicit or (
            facts.absent_symbols if not facts.verified_symbols and not facts.referenced_symbols else []
        )
        if target_absent:
            missing_syms = ", ".join(f"`{s}`" for s in target_absent)
            lines = [
                f"No — there is no symbol, function, method, or class named {missing_syms} in the indexed codebase."
            ]
            if facts.file_inventories:
                lines.append("")
                lines.append(format_file_inventory_summary(facts))
            return "\n".join(lines)
    return None
