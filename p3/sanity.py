"""Six mandatory pre-write hard sanity checks before any disk write occurs."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from p1.scanner import is_excluded_rel_path
from p3.schemas import PatchProposal

MAX_TOUCHED_FILES = 3
MAX_SHRINK_RATIO = 0.60

LEAKED_MARKERS: tuple[str, ...] = (
    "<<<IOC_FILE:",
    "<<<END_IOC_FILE>>>",
    "[RETRIEVED CODE CHUNKS]",
    "[VERIFIED INDEX FACTS]",
    "--- Chunk ",
    "<<<<<<<",
    "=======",
    ">>>>>>>",
)

_CHUNK_HEADER_RE = re.compile(
    r"^(?:File:\s+\S+\s+\|\s+(?:module|class|method|function|section|config|block):|chunk #\d+\s+—\s+starts at line \d+)",
    re.MULTILINE,
)
_REGEX_PY_STUB_RE = re.compile(
    r"^[ \t]*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?:->[^:]+)?:\s*(?:pass|\.\.\.|return(?:\s+None)?|raise\s+NotImplementedError(?:\(\))?)\s*(?:#.*)?$",
    re.MULTILINE,
)
_NON_PY_STUB_RE = re.compile(
    r"(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*\{\s*(?:return(?:\s+null)?\s*;)?\s*\}"
)


@dataclass(frozen=True)
class SanityCheckResult:
    """Hard refusal status and exact reasons explaining why a patch was rejected."""

    ok: bool
    reasons: list[str]


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_stub_statement(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return stmt.value.value is Ellipsis
    if isinstance(stmt, ast.Return):
        if stmt.value is None:
            return True
        if isinstance(stmt.value, ast.Constant) and stmt.value.value is None:
            return True
        return False
    if isinstance(stmt, ast.Raise) and stmt.exc is not None:
        exc = stmt.exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
        if (
            isinstance(exc, ast.Call)
            and isinstance(exc.func, ast.Name)
            and exc.func.id == "NotImplementedError"
        ):
            return True
    return False


def _find_python_stub_functions(source: str) -> list[str]:
    """Return function/method names whose body is only pass, ..., return None, or NotImplementedError."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [m.group(1) for m in _REGEX_PY_STUB_RE.finditer(source)]

    stubs: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = list(node.body)
        if body and _is_docstring_expr(body[0]):
            body = body[1:]
        if not body or (len(body) == 1 and _is_stub_statement(body[0])):
            stubs.append(node.name)
    return stubs


def _safe_target_path(rel_path: str, target_root: Path) -> tuple[Path | None, str | None]:
    cleaned = rel_path.strip()
    if (
        not cleaned
        or Path(cleaned).is_absolute()
        or ".." in Path(cleaned).parts
        or "\\" in cleaned
        or is_excluded_rel_path(cleaned)
    ):
        return None, f"Refusing unsafe or excluded path: '{rel_path}'"

    root = Path(target_root).resolve()
    candidate = root / cleaned
    if candidate.is_symlink():
        return None, f"Refusing symlink target: '{rel_path}'"
    try:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root) or resolved == root:
            return None, f"Path escapes target workspace: '{rel_path}'"
    except OSError as exc:
        return None, f"Invalid path '{rel_path}': {exc}"
    return candidate, None


def validate_patch_sanity(patch: PatchProposal, target_root: Path) -> SanityCheckResult:
    """Enforce all six mandatory hard sanity checks before any byte touches disk."""
    reasons: list[str] = []
    root = Path(target_root).resolve()

    # Check 6: File touch limit (>3 files or 0 files or duplicate paths).
    if len(patch.files) == 0:
        reasons.append("Patch proposes 0 file changes.")
        return SanityCheckResult(ok=False, reasons=reasons)
    if len(patch.files) > MAX_TOUCHED_FILES:
        reasons.append(
            f"Patch touches {len(patch.files)} files, exceeding the hard limit of {MAX_TOUCHED_FILES}."
        )

    seen_paths: set[str] = set()
    for item in patch.files:
        if item.path in seen_paths:
            reasons.append(f"Duplicate patch entry for path '{item.path}'.")
            continue
        seen_paths.add(item.path)

        abs_path, path_err = _safe_target_path(item.path, root)
        if path_err is not None or abs_path is None:
            reasons.append(path_err or f"Invalid path '{item.path}'.")
            continue

        # Check 2: Create vs existing / Modify+Delete vs missing.
        if item.op == "create" and abs_path.exists():
            reasons.append(f"Cannot create '{item.path}': file already exists (use 'modify').")
            continue
        if item.op in ("modify", "delete") and not abs_path.is_file():
            reasons.append(f"Cannot {item.op} '{item.path}': file does not exist.")
            continue

        if item.op == "delete":
            continue

        new_content = item.content
        stripped = new_content.strip()

        # Check 1: Leaked retrieval/prompt markers or outer markdown code fences.
        for marker in LEAKED_MARKERS:
            if marker in new_content:
                reasons.append(
                    f"Retrieval or prompt marker '{marker}' leaked into '{item.path}'."
                )
        if _CHUNK_HEADER_RE.search(new_content):
            reasons.append(f"Chunk retrieval header leaked into '{item.path}'.")
        if not item.path.endswith(".md") and (
            new_content.lstrip().startswith("```") or new_content.rstrip().endswith("```")
        ):
            reasons.append(f"Markdown code fence leaked into '{item.path}'.")

        # Check 3: Replacing non-empty file (or creating) with "", "None", or "null".
        old_content = ""
        if item.op == "modify":
            old_content = abs_path.read_text(encoding="utf-8")
            if old_content.strip() and stripped in ("", "None", "null"):
                reasons.append(
                    f"Refusing to replace non-empty '{item.path}' with empty/null content ({stripped!r})."
                )
        elif stripped in ("", "None", "null"):
            reasons.append(
                f"Refusing to create '{item.path}' with empty/null content ({stripped!r})."
            )

        # Check 5: >60% shrinkage of an existing file.
        if item.op == "modify" and len(old_content) > 0:
            shrink_ratio = (len(old_content) - len(new_content)) / len(old_content)
            if shrink_ratio > MAX_SHRINK_RATIO:
                reasons.append(
                    f"Modification shrinks '{item.path}' by {shrink_ratio * 100:.1f}% "
                    f"({len(old_content)} -> {len(new_content)} chars), exceeding 60% limit."
                )

        # Check 4: Stub-only function/method definitions.
        if item.path.endswith(".py"):
            stubs = _find_python_stub_functions(new_content)
            if stubs:
                reasons.append(
                    f"Stub-only function body detected in '{item.path}': {', '.join(stubs)}."
                )
        elif Path(item.path).suffix.lower() in {".js", ".ts", ".jsx", ".tsx"}:
            js_stubs = [m.group(1) for m in _NON_PY_STUB_RE.finditer(new_content)]
            if js_stubs:
                reasons.append(
                    f"Stub-only function body detected in '{item.path}': {', '.join(js_stubs)}."
                )

    return SanityCheckResult(ok=(len(reasons) == 0), reasons=reasons)
