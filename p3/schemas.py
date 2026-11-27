"""Pydantic v2 schemas for Part 3 structured JSON patches and validation loop trace."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class FilePatchOp(BaseModel):
    """Single deterministic file operation inside a generated JSON patch."""

    path: str = Field(..., min_length=1)
    op: Literal["create", "modify", "delete"]
    content: str = ""

    @model_validator(mode="before")
    @classmethod
    def _preserve_null_for_sanity(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("content") is None:
            copied = dict(data)
            copied["content"] = "" if copied.get("op") == "delete" else "null"
            return copied
        return data


class PatchProposal(BaseModel):
    """Top-level structured JSON patch schema emitted by the local coder LLM."""

    summary: str = Field(..., min_length=1)
    files: list[FilePatchOp]


class PatchRequest(BaseModel):
    """User intent and retry budget for running the Part 3 patch loop."""

    intent: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=25)
    max_attempts: int = Field(default=3, ge=1, le=3)

    @model_validator(mode="before")
    @classmethod
    def _coerce_intent_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "intent" not in data:
            for alias in ("query", "prompt"):
                if alias in data and data[alias] is not None:
                    copied = dict(data)
                    copied["intent"] = copied[alias]
                    return copied
        return data


class AttemptRecord(BaseModel):
    """Diagnostic record for one attempt inside the generate-sanity-apply-validate loop."""

    attempt: int
    outcome: Literal[
        "committed",
        "generation_failed",
        "sanity_refused",
        "validation_failed",
    ]
    summary: str = ""
    patch: PatchProposal | None = None
    validation_command: str = ""
    error: str = ""


class PatchResponse(BaseModel):
    """Final result returned after either committing a validated patch or rolling back."""

    status: Literal["COMMITTED", "ROLLED_BACK"]
    intent: str
    k: int
    max_attempts: int
    attempts: list[AttemptRecord]
    final_patch: PatchProposal | None = None
    rollback_verified: bool = False
    total_chunks: int
    model: str
    latency_ms: float
