# Inception-of-Context (IoC)

A **100% local, zero-cloud AI-Native Engineering assistant** running in isolated Docker containers. Zero external LLM API calls are made at any point.

## Architecture & Repository Layout

Following Chapters IV and VIII, all project source and configuration live inside `p1/`, `p2/`, and `p3/` alongside this `README.md`, `Makefile`, and `.gitignore`:

```text
.
├── p1/          # Part 1: Logical AST/config chunker, offline embeddings, ChromaDB & watcher
├── p2/          # Part 2: FastAPI Architect server, hybrid Dense+BM25 RAG & symbol pre-resolver
├── p3/          # Part 3: Docker Compose stack, JSON patch generator, 6 sanity checks & rollback loop
├── Makefile     # Peer-friendly entry points to build, run, pull models & test
└── README.md    # Project usage and architecture overview
```

### Progressive Package Design (`p1 <- p2 <- p3`)

- **`p1`**: Self-contained indexing, logical chunking, incremental vector storage, and file watching.
- **`p2`**: Imports `p1` (`IndexStore`, `ProjectWatcher`) and layers the HTTP API, hybrid retrieval (`ChromaDB` + `BM25`), anti-hallucination symbol facts, and local `Ollama` Q&A on top.
- **`p3`**: Imports `p1` and `p2` to orchestrate the generate → sanity-check → atomic `*.ioc.tmp` apply → validate → retry/rollback loop.

### Runtime Workspace Isolation

The target demo codebase lives as a clean read-only seed in `p1/demo_seed/` and is copied into a gitignored runtime directory (`.workspace_runtime/`) by `make reset-demo`. Any patches, deletions, or test runs during evaluation stay isolated from tracked Git files.

## Quickstart

```bash
# 1. Start the full containerized stack (defaults: qwen2.5:3b + qwen2.5-coder:3b)
make up

# 2. Pull local 3B models into the isolated Ollama Docker volume
make pull-models

# 3. Open the Architect Dashboard
#    http://localhost:8000
```

### Stage & Model Overrides

```bash
# Run only a specific stage (p1, p2, or p3)
make p1
make p2
make p3

# Use a single lighter model for both Q&A and Patch Loop (~1.9 GB total)
make up ASK_MODEL=qwen2.5-coder:3b CODE_MODEL=qwen2.5-coder:3b
make pull-models ASK_MODEL=qwen2.5-coder:3b CODE_MODEL=qwen2.5-coder:3b

# Reset target workspace to clean demo seed or tear down
make reset-demo
make down
```
