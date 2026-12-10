"""Context builder and structured JSON patch generator for Part 3."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from p1.scanner import scan_workspace
from p1.store import IndexStore
from p2.facts import resolve_index_facts
from p2.ollama_client import OllamaClient
from p2.retriever import HybridRetriever
from p3.schemas import PatchProposal

_MAX_CONTEXT_CHARS = 9500

_SYSTEM_PROMPT = """You are a precise local code-modification engine.
Return ONLY valid JSON matching this exact schema:
{
  "summary": "[ACTION]: concise summary of the changes made, in imperative tense, max 20 words]",
  "files": [
    {
      "path": "[FILE_PATH]",
      "op": "modify",
      "content": "[NEW FILE CONTENTS OR MODIFIED CONTENTS]"
    }
  ]
}

Strict rules:
1. Never return a diff or partial snippet. For "modify", "content" MUST contain the COMPLETE post-change file preserving the exact file header (module docstring and any `from __future__ import ...` at the very top), all existing imports, classes, functions, and unrelated code.
2. Use "modify" if the file path is listed in [EXISTING WORKSPACE FILES]. Only use "create" for a brand-new path that does not exist yet.
3. Never write stub function bodies (pass, ..., return None, NotImplementedError). Implement full working logic.
4. "content" must be plain source text only, with no formatting wrappers or <<<IOC_FILE markers.
5. Touch at most 3 files total. Output JSON only."""


def _strip_outer_json_fence(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*\n?", "", stripped)
        stripped = re.sub(r"\n?```\s*$", "", stripped)
    return stripped.strip()


def _unwrap_accidental_code_fence(files_data: Any) -> None:
    """Strip an outer markdown fence if a 3B coder LLM wrapped a whole source file in one."""
    if not isinstance(files_data, list):
        return
    fence_re = re.compile(r"^\s*```[A-Za-z0-9_+-]*\r?\n(.*?)\r?\n```\s*$", re.DOTALL)
    for entry in files_data:
        if not isinstance(entry, dict):
            continue
        path = str(entry.get("path", ""))
        content = entry.get("content")
        if path.endswith(".md") or not isinstance(content, str):
            continue
        match = fence_re.match(content)
        if match:
            entry["content"] = match.group(1)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = _strip_outer_json_fence(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response did not contain a valid JSON patch object.")


def _select_candidate_files(
    intent: str,
    target_root: Path,
    store: IndexStore,
    retriever: HybridRetriever,
    k: int,
) -> tuple[list[str], list[str], str]:
    """Select candidate full-file contexts and build a concise workspace symbol map."""
    scanned = scan_workspace(target_root, exclude_paths=[store.chroma_dir])
    existing_paths = [item.rel_path for item in scanned]
    facts = resolve_index_facts(intent, store)
    chunks = retriever.retrieve(intent, k=k)

    ordered_candidates: list[str] = []
    for path in facts.mentioned_files:
        if path in existing_paths and path not in ordered_candidates:
            ordered_candidates.append(path)
    for chunk in chunks:
        path = chunk["file_path"]
        if path in existing_paths and path not in ordered_candidates:
            ordered_candidates.append(path)

    # Include compact symbol inventory across files so cross-file imports stay accurate.
    records = store.get_all_records()
    symbols_by_file: dict[str, list[str]] = {p: [] for p in existing_paths}
    for rec in records:
        if rec["symbol_type"] in ("class", "function", "method") and not rec["symbol_name"].startswith("<"):
            symbols_by_file.setdefault(rec["file_path"], []).append(rec["qualname"])

    inventory_lines = [
        f"- {fpath}: {', '.join(symbols_by_file.get(fpath, [])) or '(config/text)'}"
        for fpath in existing_paths
    ]
    return existing_paths, ordered_candidates[:3], "\n".join(inventory_lines)


def _format_candidate_files(target_root: Path, candidate_paths: list[str]) -> str:
    sections: list[str] = []
    budget = _MAX_CONTEXT_CHARS
    for rel_path in candidate_paths:
        abs_path = target_root / rel_path
        if not abs_path.is_file():
            continue
        text = abs_path.read_text(encoding="utf-8")
        if len(text) > budget and sections:
            continue
        budget -= len(text)
        sections.append(f"<<<IOC_FILE:{rel_path}>>>\n{text}\n<<<END_IOC_FILE>>>")
    return "\n\n".join(sections) if sections else "(no existing candidate files selected)"


class PatchGenerator:
    """Assembles code context and prompts the local coder model for JSON patches."""

    def __init__(
        self,
        target_root: Path,
        store: IndexStore,
        retriever: HybridRetriever,
        llm: OllamaClient,
        *,
        code_model: str = "qwen2.5-coder:3b",
        num_ctx: int = 4096,
    ) -> None:
        self.target_root = Path(target_root).resolve()
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.code_model = code_model
        self.num_ctx = num_ctx

    def generate(
        self,
        intent: str,
        *,
        k: int = 5,
        prior_feedback: str = "",
    ) -> PatchProposal:
        _, candidate_paths, inventory = _select_candidate_files(
            intent,
            self.target_root,
            self.store,
            self.retriever,
            k,
        )
        file_blocks = _format_candidate_files(self.target_root, candidate_paths)

        parts = [
            f"[EXISTING WORKSPACE FILES]\n{inventory}",
            f"[CANDIDATE FILES (COMPLETE CURRENT CONTENTS)]\n{file_blocks}",
            f"[USER INTENT]\n{intent}",
        ]
        if prior_feedback.strip():
            parts.append(
                "[PREVIOUS ATTEMPT FAILURES — FIX ALL OF THESE WITHOUT REINTRODUCING EARLIER ERRORS]\n"
                f"{prior_feedback.strip()}"
            )

        raw_response = self.llm.chat(
            self.code_model,
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(parts)},
            ],
            temperature=0.1,
            num_ctx=self.num_ctx,
            format_json=True,
        )
        data = _extract_json_object(raw_response)
        _unwrap_accidental_code_fence(data.get("files"))
        return PatchProposal.model_validate(data)
