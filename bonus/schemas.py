"""Pydantic v2 schemas for the Bonus extensions of Inception-of-Context.

The Bonus stack layers four local developer-experience / autonomous operations
features on top of Parts 1-3: on-demand full re-indexing, dry-run unified diff
generation (zero disk writes), automatic Git commits with LLM-drafted messages,
and a Docker crash watcher that self-heals crashing demo containers.

These models are the wire contract for ``bonus/app.py`` and the JSON bodies
returned by the Bonus HTTP routes. The module is intentionally dependency-light:
Pydantic v2 plus ``p3.schemas.PatchProposal`` (so dry-run results can embed the
validated structured patch without duplicating its shape).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from p3.schemas import PatchProposal

__all__ = [
    "ReindexResponse",
    "FileDiffItem",
    "DryRunRequest",
    "DryRunResponse",
    "GitCommitResult",
    "BonusPatchRequest",
    "BonusPatchResponse",
    "DockerWatcherStatus",
]

# Caller-facing aliases for the free-text intent, matching the convention used by
# p3.PatchRequest and p2 schemas: "query" and "prompt" are interchangeable.
_INTENT_ALIASES: tuple[str, ...] = ("query", "prompt")


def _coerce_intent_alias(data: Any) -> Any:
    """Return a copy of ``data`` with ``intent`` filled from a query/prompt alias.

    An explicit, non-blank ``intent`` always wins. Used by both request models so
    callers can post either ``{"intent": ...}`` or ``{"query": ...}`` /
    ``{"prompt": ...}`` without changing the endpoint contract.
    """
    if not isinstance(data, dict):
        return data
    intent = data.get("intent")
    if isinstance(intent, str) and intent.strip():
        return data
    for alias in _INTENT_ALIASES:
        candidate = data.get(alias)
        if isinstance(candidate, str) and candidate.strip():
            copied = dict(data)
            copied["intent"] = candidate
            return copied
    return data


class ReindexResponse(BaseModel):
    """Exact outcome of a manual full-workspace re-index (``POST /reindex``).

    Mirrors ``p1.store.WorkspaceSyncSummary`` plus the watcher-baseline refresh
    and SSE broadcast bookkeeping performed by the Bonus route. Counts are
    chunk-level, matching the Part 1 incremental sync semantics.
    """

    status: str = "ok"
    message: str = ""
    files_scanned: int = Field(default=0, ge=0)
    files_removed: int = Field(default=0, ge=0)
    files_indexed: int = Field(default=0, ge=0)
    chunks_added: int = Field(default=0, ge=0)
    chunks_updated: int = Field(default=0, ge=0)
    chunks_relocated: int = Field(default=0, ge=0)
    chunks_deleted: int = Field(default=0, ge=0)
    chunks_unchanged: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    watcher_baseline_refreshed: bool = False
    sse_event_published: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    reindexed_at: str = ""


class FileDiffItem(BaseModel):
    """One file's before/after view plus unified diff and change counters.

    ``old`` is the pre-patch file text (empty for ``create``), ``new`` is the
    post-patch text (empty for ``delete``), and ``diff`` is the colorizable
    unified diff produced by ``difflib.unified_diff`` with 3 lines of context.
    """

    path: str = Field(..., min_length=1)
    op: Literal["create", "modify", "delete"]
    old: str = ""
    new: str = ""
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)
    diff: str = ""

    @model_validator(mode="before")
    @classmethod
    def _normalize_optional_text(cls, data: Any) -> Any:
        """Treat JSON ``null`` old/new content as empty strings."""
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        changed = False
        for key in ("old", "new"):
            if copied.get(key) is None:
                copied[key] = ""
                changed = True
        return copied if changed else data

    @property
    def total_changes(self) -> int:
        """Total removed/added lines across this file."""
        return self.additions + self.deletions


class DryRunRequest(BaseModel):
    """Request for ``POST /patch/dry-run``.

    Runs the full generate -> 6-sanity-check pipeline and returns diffs only;
    never mutates the workspace, the Git index, or the Chroma index.
    """

    intent: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=25)
    max_attempts: int = Field(default=3, ge=1, le=3)
    code_model: str = ""
    validation_command: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_intent(cls, data: Any) -> Any:
        return _coerce_intent_alias(data)


class DryRunResponse(BaseModel):
    """Result of a dry run: the validated patch, per-file diffs, and totals.

    A refused proposal still returns a response (HTTP 200) with ``refused=True``
    and ``reason`` describing the failing sanity check, matching the loop's
    ``sanity_refused`` outcome.
    """

    intent: str = ""
    k: int = 5
    max_attempts: int = 3
    proposal: PatchProposal | None = None
    files: list[FileDiffItem] = Field(default_factory=list)
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)
    diff: str = ""
    would_commit: bool = False
    refused: bool = False
    reason: str = ""
    total_chunks: int = Field(default=0, ge=0)
    model: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None


class GitCommitResult(BaseModel):
    """Outcome of the optional auto-commit step for a committed patch.

    ``committed`` is True only when a new commit was actually created; ``skipped``
    covers dry runs, already-clean worktrees, or disabled auto-commit, and
    ``error`` carries the git failure message when committing raised.
    """

    attempted: bool = False
    committed: bool = False
    skipped: bool = False
    created_repository: bool = False
    commit_hash: str = ""
    short_hash: str = ""
    message: str = ""
    files_changed: list[str] = Field(default_factory=list)
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)
    branch: str = ""
    error: str | None = None


class BonusPatchRequest(BaseModel):
    """Request for ``POST /patch/bonus``.

    Extends ``p3.PatchRequest`` with bonus toggles: ``dry_run`` previews the
    loop without touching disk, ``auto_commit`` creates a conventional Git commit
    after a green validation, and ``commit_message`` optionally overrides the
    LLM-drafted subject/body.
    """

    intent: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=25)
    max_attempts: int = Field(default=3, ge=1, le=3)
    dry_run: bool = False
    auto_commit: bool = False
    commit_message: str | None = None
    include_diffs: bool = True
    code_model: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_intent_from_aliases(cls, data: Any) -> Any:
        """Coerce ``query``/``prompt`` into ``intent`` when intent is missing/blank."""
        return _coerce_intent_alias(data)


class BonusPatchResponse(BaseModel):
    """Result of ``POST /patch/bonus`` (or a dry-run variant thereof).

    Mirrors the ``p3.PatchResponse`` envelope (``status``, ``intent``, ``k``,
    ``max_attempts``, ``attempts``, ``final_patch``, ``rollback_verified``,
    ``total_chunks``, ``model``, ``latency_ms``) and adds bonus-only fields:
    the unified diff preview, per-file diffs, reindex counters, and the optional
    ``GitCommitResult``.
    """

    status: Literal[
        "COMMITTED",
        "ROLLED_BACK",
        "DRY_RUN_OK",
        "DRY_RUN_REFUSED",
    ] = "COMMITTED"
    intent: str = ""
    k: int = 5
    max_attempts: int = 3
    dry_run: bool = False
    auto_commit: bool = False
    attempts: list[Any] = Field(default_factory=list)
    final_patch: PatchProposal | None = None
    rollback_verified: bool = False
    total_chunks: int = Field(default=0, ge=0)
    model: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    files_changed: list[str] = Field(default_factory=list)
    diffs: list[FileDiffItem] = Field(default_factory=list)
    unified_diff: str = ""
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)
    chunks_added: int = Field(default=0, ge=0)
    chunks_updated: int = Field(default=0, ge=0)
    chunks_relocated: int = Field(default=0, ge=0)
    chunks_deleted: int = Field(default=0, ge=0)
    chunks_unchanged: int = Field(default=0, ge=0)
    git_commit: GitCommitResult | None = None
    commit: GitCommitResult | None = None
    commit_hash: str = ""
    refused: bool = False
    reason: str = ""
    error: str | None = None
    message: str = ""


class DockerWatcherStatus(BaseModel):
    """Status/lifecycle snapshot for the Docker SDK crash watcher.

    Returned by ``GET /docker/status`` and by ``POST /docker/start|stop``. All
    fields are safe to render in the dashboard even when Docker is unavailable
    (the watcher degrades gracefully instead of raising).
    """

    available: bool = False
    running: bool = False
    watching: bool = False
    container: str = ""
    container_id: str = ""
    image: str = ""
    state: str = "unknown"
    status: str = "disabled"
    triggers: int = Field(default=0, ge=0)
    last_trigger_at: str = ""
    cooldown_seconds: int = Field(default=60, ge=0)
    recent_log_excerpt: str = ""
    last_error: str | None = None
    started_at: str = ""