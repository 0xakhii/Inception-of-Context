"""Pydantic request and response schemas for Part 2 retrieval and grounded Q&A."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


def _coerce_query_alias(data: Any) -> Any:
    """Accept 'query', 'intent', or 'question' interchangeably from callers."""
    if isinstance(data, dict) and "query" not in data:
        for alias in ("intent", "question"):
            if alias in data and data[alias] is not None:
                copied = dict(data)
                copied["query"] = copied[alias]
                return copied
    return data


class ContextRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=25)

    @model_validator(mode="before")
    @classmethod
    def _normalize_query(cls, data: Any) -> Any:
        return _coerce_query_alias(data)


class RetrievedChunkItem(BaseModel):
    chunk_id: str
    file_path: str
    symbol_name: str
    qualname: str
    symbol_type: str
    parent_class: str = ""
    signature: str = ""
    start_line: int
    end_line: int
    content: str
    similarity: float
    bm25_score: float = 0.0
    score: float


class ContextResponse(BaseModel):
    query: str
    k: int
    total_indexed: int
    chunks: list[RetrievedChunkItem]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=25)
    session_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_query(cls, data: Any) -> Any:
        return _coerce_query_alias(data)


class AskResponse(BaseModel):
    query: str
    k: int
    session_id: str
    answer: str
    sources: list[RetrievedChunkItem]
    facts: dict[str, Any]
    model: str
    latency_ms: float
