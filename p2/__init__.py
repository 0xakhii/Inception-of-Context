"""Part 2 (p2): Architect HTTP API & Grounded Hybrid RAG.

Exposes the FastAPI server sharing a single ChromaDB client per process with
the Part 1 watcher, hybrid dense + BM25 code retrieval, deterministic symbol
fact pre-resolution (anti-hallucination gate), and local Ollama Q&A (/ask).

Dependency rule: p2 imports from p1 only (p1 <- p2).
"""
