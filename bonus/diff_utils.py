"""Side-effect-free unified diff computation for the IoC bonus layer.

This module never writes, shells out, or touches git/docker.  It only reads the
pre-patch bytes of files inside ``target_root`` (required for ``modify`` and
``delete`` operations) and produces in-memory unified diffs with
:mod:`difflib`, so a dry-run leaves the workspace byte-for-byte untouched.

Public API
----------
compute_patch_diffs(patch, target_root) -> list[FileDiffItem | dict]
compute_total_counts(items) -> tuple[int, int]
format_combined_diff(items) -> str
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any, Iterable

try:  # p3 is a hard dependency of the bonus layer
    from p3.schemas import PatchProposal  # noqa: F401 - public typing only
except Exception:  # pragma: no cover
    PatchProposal = Any  # type: ignore[misc,assignment]

try:  # bonus/schemas.py is authored in parallel; never hard-depend on it
    from bonus.schemas import FileDiffItem as _SchemaFileDiffItem
except Exception:  # pragma: no cover - schema module missing or import error
    _SchemaFileDiffItem = None

__all__ = [
    "compute_patch_diffs",
    "compute_total_counts",
    "format_combined_diff",
]


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a pydantic model or a plain mapping."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _read_text(path: Path) -> str:
    """Read ``path`` as UTF-8 text, degrading gracefully; "" when unreadable."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _unified_diff(old: str, new: str, path: str, n: int = 3) -> str:
    """Render a unified diff with 3 lines of context and no trailing newlines."""
    return "\n".join(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
            n=n,
        )
    )


def _count_diff_lines(diff: str) -> tuple[int, int]:
    """Count added/removed lines in an already-rendered unified diff."""
    additions = 0
    deletions = 0
    in_hunks = False
    for line in diff.splitlines():
        if not in_hunks:
            # "--- a/..." / "+++ b/..." headers precede the first @@ hunk.
            if line.startswith("@@"):
                in_hunks = True
            continue
        if line.startswith("+"):
            additions += 1
        elif line.startswith("-"):
            deletions += 1
    return additions, deletions


def _plain_item(
    path: str,
    op: str,
    old: str,
    new: str,
    additions: int,
    deletions: int,
    diff: str,
) -> dict[str, Any]:
    """Dict fallback with exactly the keys the schema exposes."""
    return {
        "path": path,
        "op": op,
        "old": old,
        "new": new,
        "additions": int(additions),
        "deletions": int(deletions),
        "diff": diff,
    }


def _build_item(
    path: str,
    op: str,
    old: str,
    new: str,
    additions: int,
    deletions: int,
    diff: str,
) -> Any:
    """Return a ``FileDiffItem`` when the schema supports one, else a dict."""
    model = _SchemaFileDiffItem
    if model is None:
        # Re-check once in case bonus/schemas.py appeared after import.
        try:  # pragma: no cover - depends on parallel file arrival
            from bonus.schemas import FileDiffItem as lazy_model

            model = lazy_model
        except Exception:
            model = None

    if model is None:
        return _plain_item(path, op, old, new, additions, deletions, diff)

    try:
        fields = getattr(model, "model_fields", None)
        if fields is not None:
            # Pydantic v2 drops undeclared kwargs silently, so require the
            # fields we actually promise to fill; otherwise fall back to dicts.
            required_content = {"path", "op", "old", "new", "additions", "deletions", "diff"}
            if not required_content <= set(fields):
                return _plain_item(path, op, old, new, additions, deletions, diff)
            return model(
                path=path,
                op=op,
                old=old,
                new=new,
                additions=int(additions),
                deletions=int(deletions),
                diff=diff,
            )
        # dataclass / NamedTuple / plain object: full construction, dict on failure.
        return model(
            path=path,
            op=op,
            old=old,
            new=new,
            additions=int(additions),
            deletions=int(deletions),
            diff=diff,
        )
    except Exception:
        # Missing/renamed/extra-forbidden fields: stay useful as plain dicts.
        return _plain_item(path, op, old, new, additions, deletions, diff)


def compute_patch_diffs(
    patch: PatchProposal,
    target_root: Path,
) -> list[Any]:
    """Build per-file diffs for ``patch`` without modifying ``target_root``.

    One entry per entry of ``patch.files``, in patch order:

    * ``create`` -- ``old=""``, ``new=content``, additions = added lines,
      deletions = 0.
    * ``modify`` -- ``old`` read from disk ("" if missing), ``new=content``.
    * ``delete`` -- ``old`` read from disk, ``new=""``, additions = 0,
      deletions = removed lines.

    Every entry carries a ``diff`` string from ``difflib.unified_diff`` with
    ``fromfile="a/<path>"``, ``tofile="b/<path>"``, ``lineterm=""``, ``n=3``.
    """
    root = Path(target_root)
    entries = _field(patch, "files", None) or []

    items: list[Any] = []
    for entry in entries:
        path = str(_field(entry, "path", "") or "")
        op = str(_field(entry, "op", "") or "")
        content = _field(entry, "content", "") or ""
        if not isinstance(content, str):
            content = str(content)

        if op == "create":
            old = ""
            new = content
        elif op == "delete":
            old = _read_text(root / path) if (root / path).is_file() else ""
            new = ""
        else:  # modify (and any unknown op: treat as modify)
            old = _read_text(root / path) if (root / path).is_file() else ""
            new = content

        diff = _unified_diff(old, new, path)
        additions, deletions = _count_diff_lines(diff)
        if op == "create":
            # A create is a pure add; never carry over old-file deletions.
            deletions = 0
        elif op == "delete":
            # A delete is a pure removal; never carry over additions.
            additions = 0

        items.append(
            _build_item(
                path=path,
                op=op,
                old=old,
                new=new,
                additions=additions,
                deletions=deletions,
                diff=diff,
            )
        )
    return items


def compute_total_counts(items: Iterable[Any]) -> tuple[int, int]:
    """Return ``(total_additions, total_deletions)`` across ``items``."""
    additions = 0
    deletions = 0
    for item in items:
        additions += int(_field(item, "additions", 0) or 0)
        deletions += int(_field(item, "deletions", 0) or 0)
    return additions, deletions


def format_combined_diff(items: Iterable[Any]) -> str:
    """Join per-file diffs, each preceded by a ``diff --git a/... b/...`` header."""
    blocks: list[str] = []
    for item in items:
        path = str(_field(item, "path", "") or "")
        diff = _field(item, "diff", "") or ""
        if not isinstance(diff, str):
            diff = str(diff)
        header = f"diff --git a/{path} b/{path}"
        blocks.append(f"{header}\n{diff}" if diff else header)
    return "\n".join(blocks)