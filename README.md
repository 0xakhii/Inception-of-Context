# Inception-of-Context (IoC)

A **100% local, zero-cloud AI-Native Engineering assistant** running in isolated Docker containers. Zero external LLM API calls are made at any point.

## Architecture & Repository Layout

Following Chapters IV and VIII, all mandatory source and configuration live inside `p1/`, `p2/`, and `p3/`, with optional bonus extensions in `bonus/`, alongside this `README.md`, `Makefile`, and `.gitignore`:

```text
.
├── p1/          # Part 1: Logical AST/config chunker, offline embeddings, ChromaDB & watcher
├── p2/          # Part 2: FastAPI Architect server, hybrid Dense+BM25 RAG & symbol pre-resolver
├── p3/          # Part 3: Docker Compose stack, JSON patch generator, 6 sanity checks & rollback loop
├── bonus/       # Bonus: Manual re-index, dry-run diffs, auto Git commit, Docker crash-watcher & SSE progress
├── Makefile     # Peer-friendly entry points to build, run, pull models & test
└── README.md    # Living project guide and file-by-file documentation
```

### Progressive Package Design (`p1 <- p2 <- p3`)

- **`p1`**: Self-contained file discovery, logical AST/config chunking, offline vector storage, and incremental watching.
- **`p2`**: Imports `p1` and layers the Architect HTTP API, hybrid retrieval (`ChromaDB` + `BM25`), anti-hallucination symbol pre-resolution, and local `Ollama` Q&A on top.
- **`p3`**: Imports `p1` and `p2` to orchestrate structured JSON patch generation, 6 hard sanity refusals, atomic `*.ioc.tmp` + `os.replace` writes, configurable validation, and verified rollback.

### Runtime Workspace Isolation

The target demo codebase lives as a clean read-only seed in `p1/demo_seed/` and is copied into a gitignored runtime directory (`.workspace_runtime/`) by `make reset-demo`. Any patches, deletions, or test runs stay completely isolated from tracked Git files.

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

---

## Component & File Reference

This section is updated after every task so every file in the repository is documented with its purpose and behavior.

### Root Files (Task 0.1)

| File | Role & Behavior |
|---|---|
| `Makefile` | Peer-ready entry points (`up`, `p1`, `p2`, `p3`, `bonus`, `bonus-down`, `bonus-logs`, `pull-models`, `reset-demo`, `down`, `ps`, `logs`, `test`, `clean`, `fclean`) propagating `ASK_MODEL`, `CODE_MODEL`, `MAX_LOADED_MODELS`, `OLLAMA_NUM_THREAD`, and `PORT`. |
| `.gitignore` | Blocks LLM weights (`*.gguf`, `*.onnx`, `*.bin`, `*.safetensors`, `*.pt`), ChromaDB folders (`.chroma/`, `chroma_data/`), temp files (`*.ioc.tmp`, `.ioc_snapshots/`), `.workspace_runtime/`, and `en.subject.pdf` from ever entering Git. |
| `README.md` | Living project manual documenting architecture, commands, and every repository file. |

### Container & Runtime Stack (Task 0.2)

| File | Role & Behavior |
|---|---|
| `p1/requirements.txt` | Pinned CPU-only Python dependencies (`chromadb`, `onnxruntime`, `fastapi`, `uvicorn`, `watchdog`, `rank-bm25`, `httpx`, `pyyaml`, `pydantic`, `pytest`, `docker`) avoiding unnecessary CUDA/PyTorch bloat. |
| `p1/Dockerfile` | Builds the `architect` image on `python:3.12-slim`, disables Chroma telemetry, pre-downloads and verifies `all-MiniLM-L6-v2` (`ONNXMiniLM_L6_V2`, 384-dim) at build time, copies `p1/`, `p2/`, `p3/`, and `bonus/`, and sets `HF_HUB_OFFLINE=1` for 100% offline runtime inference. |
| `p3/docker-compose.yml` | Runs `ollama` (`ollama/ollama:latest` with `ollama_data` volume) and `architect` (`chroma_data` volume mounted at `/data/chroma` outside `/workspace` to avoid watcher self-triggering) on isolated bridge network `ioc_net`. |
| `p3/entrypoint.sh` | Container entrypoint dispatching cleanly by `IOC_STAGE` (`p1`, `p2`, `p3`, or `bonus`) with a bootstrap `/status` fallback during early setup. |

### Target Demo Seed Application (Task 0.3)

| File | Role & Behavior |
|---|---|
| `p1/demo_seed/ioc.config.yml` | Configures Part 3 validation (`python -m py_compile {files} && python -m unittest discover -s tests -p 'test_*.py'`, 30s timeout). |
| `p1/demo_seed/README.md` | Three-section Markdown overview exercising heading-based Markdown chunking. |
| `p1/demo_seed/main.py` | CLI entry point with `greet()`, `farewell()`, `quote()`, `additional_message()`, and `main()` importing `NoteService` and `cli` helpers. |
| `p1/demo_seed/notes/__init__.py` | Exports `Note`, `Storage`, and `NoteService`. |
| `p1/demo_seed/notes/storage.py` | `@dataclass` `Note` (tests decorator-inclusive AST line ranges) and in-memory `Storage` CRUD class. |
| `p1/demo_seed/notes/service.py` | `NoteService` class with six methods (`__init__`, `create`, `find`, `search`, `by_tag`, `remove`) for AST method chunking and cross-file patch targets. |
| `p1/demo_seed/notes/cli.py` | Standalone top-level functions `parse_args()` and `dispatch()` exercising top-level AST function chunking. |
| `p1/demo_seed/tests/test_service.py` | Five stdlib `unittest` checks validating note creation, blank-title rejection, search, tag lookup, deletion, and greetings. |

### Part 1 — Indexing & Synchronization (`p1/`)

| File | Role & Behavior |
|---|---|
| `p1/__init__.py` | Package declaration for Part 1 (`p1` has zero dependencies on `p2` or `p3`). |
| `p1/scanner.py` | **Task 1.1** — Safe top-down workspace scanner. Prunes `node_modules`, `.git`, `dist`, `build`, `venv`, `.venv`, `__pycache__`, hidden directories, and custom `exclude_paths` (such as ChromaDB) in-place during `os.walk`; rejects `*.ioc.tmp`, swap files, oversized files, escaping symlinks, and binaries (null-byte check + UTF-8 incremental decoder safe across the 8 KB probe boundary); exposes `is_excluded_rel_path()` so deleted-file watcher events are filtered without touching disk. |
| `p1/chunker.py` | **Task 1.2** — Logical AST/config/Markdown/regex chunker (`CodeChunk`). Uses Python `ast.parse` with decorator-inclusive line ranges, splits `ClassDef` headers from individual nested methods (`parent_class` + `qualname`), chunks Markdown headings ignoring fenced code blocks, splits nested YAML/TOML/JSON sections while keeping flat configs intact, falls back to regex on `SyntaxError` or non-Python code, and hashes `chunk_id + content` independently of line offsets so line shifts above don't trigger redundant re-embeddings. |
| `p1/store.py` | **Task 1.3** — Offline `ONNXMiniLM_L6_V2` (`all-MiniLM-L6-v2`) embedder and incremental `IndexStore` backed by a process-wide singleton `chromadb.PersistentClient`. Compares stored SHA-256 `content_hash` per chunk so unchanged chunks compute zero embeddings, line-shifted chunks update metadata without re-embedding, modified chunks upsert individually, and deleted files purge their chunks cleanly. Exposes `revision` for downstream BM25 cache invalidation. |
| `p1/watcher.py` | **Task 1.4** — Incremental `btrfs`/overlay-resilient `ProjectWatcher` + `EventHub`. Pairs `watchdog`'s `PollingObserver` and per-file debouncing with a periodic stat reconciliation sweep so zero edits, renames, or deletions are dropped on `btrfs` bind mounts; excludes `*.ioc.tmp`/hidden/binary paths; provides `pause()`/`resume()` for Part 3 retry loops; streams `WatchActivityEvent` records over SSE. |
| `p1/api.py` | **Task 1.5** — Reusable FastAPI runtime and Part 1 HTTP/SSE routes (`GET /`, `/status`, `/files`, `/file?path=...`, `/chunks`, `/events`) with strict path-traversal containment. |
| `p1/index.py` | **Task 1.5** — Reference Part 1 CLI (`python -m p1.index <target_dir> [--watch] [--serve]`) supporting one-shot incremental indexing, foreground watch mode, or serving the Part 1 dashboard. |
| `p1/web/index.html` | **Task 1.5** — Dark-themed 5-tab Architect dashboard shell (`Overview`, `Files`, `ChromaDB Explorer`, plus Part 2/3 tabs activated per `IOC_STAGE`). |
| `p1/web/styles.css` | **Task 1.5** — Responsive dark stylesheet including `▶` AST chunk boundary gutter markers and code/activity cards. |
| `p1/web/app.js` | **Task 1.5** — Live `EventSource` (`/events`) SSE client, interactive `Overview` file chunk bars, `Files` AST chunk marker code viewer, and `ChromaDB Explorer` filter/pagination logic. |
| `p1/tests/__init__.py` | Part 1 test package marker. |
| `p1/tests/test_scanner.py` | **Task 1.1 Tests** — Verifies exact demo seed discovery, directory pruning, binary/temp/symlink filtering, UTF-8 multi-byte boundary safety, and deleted-path filtering. |
| `p1/tests/test_chunker.py` | **Task 1.2 Tests** — Verifies logical class/method boundaries on `notes/service.py`, decorator/async ranges, `SyntaxError` regex fallback, fence-safe Markdown splitting, YAML multi-section chunking, property collision IDs, and line-shift hash stability. |
| `p1/tests/test_store.py` | **Task 1.3 Tests** — Verifies real offline ONNX embeddings, zero re-embeds on unchanged sync, single-chunk update on 1-method edit, metadata-only relocation on line shifts, file deletion cleanup, and singleton `PersistentClient`. |
| `p1/tests/test_watcher.py` | **Task 1.4 Tests** — Verifies live background file create, modify, `*.ioc.tmp`/`.git` ignore, delete cleanup, and `watcher.paused()` suppression. |
| `p1/tests/test_index_api.py` | **Task 1.5 Tests** — Verifies `p1.index` CLI one-shot run and FastAPI routes (`/`, `/status`, `/files`, `/file`, traversal `400` refusal, `/chunks` pagination). |

#### Part 1 Usage & Endpoints

```bash
# Run Part 1 standalone in Docker Compose (Overview, Files & ChromaDB Explorer)
make p1

# Or run the CLI directly inside the container
python -m p1.index /workspace --chroma-dir /data/chroma
python -m p1.index /workspace --watch --serve --port 8000
```

- `GET /status` — Indexed chunk/file counts, target & Chroma paths, configured models, watcher mode, and recent activity.
- `GET /files` — Live workspace files paired with line counts and indexed chunk counts.
- `GET /file?path=...` — Raw file content + sorted AST chunks (blocks path traversal & symlinks).
- `GET /chunks?offset=0&limit=50&file=...&q=...` — Paginated, filterable ChromaDB chunk explorer.
- `GET /events` — Live Server-Sent Events (`text/event-stream`) stream of incremental index updates.

### Part 2 — Architect HTTP API & Grounded RAG (`p2/`)

| File | Role & Behavior |
|---|---|
| `p2/__init__.py` | Package marker for Part 2 (`p1 <- p2`). |
| `p2/schemas.py` | Pydantic request/response models (`ContextRequest`, `ContextResponse`, `AskRequest`, `AskResponse`, `RetrievedChunkItem`) accepting `query`, `intent`, or `question`. |
| `p2/retriever.py` | **Hybrid Retriever** — Combines canonical `ChromaDB` cosine similarity with an in-memory `BM25Okapi` index (rebuilt lazily only when `store.revision` changes), code-aware `snake_case`/`camelCase` tokenization, and exact identifier/file-mention boosts. |
| `p2/facts.py` | **Anti-Hallucination Symbol Pre-Resolver** — Resolves authoritative AST file inventories and exact symbol occurrences from `IndexStore` before the 3B LLM speaks; catches missing-file and fake-symbol existence traps deterministically. |
| `p2/ollama_client.py` | **Local-Only Ollama Client** — Enforces localhost/Docker-network URL validation (`validate_local_ollama_url` rejects remote endpoints), auto-pulls missing local models into `ollama_data`, and calls `/api/chat`. |
| `p2/rag.py` | **Grounded RAG Service** — Feeds `[VERIFIED INDEX FACTS]` + hybrid-ranked chunks to `qwen2.5:3b` (`temperature=0.0`), maintains bounded per-session history, and verifies file inventory answers against real AST symbols. |
| `p2/app.py` | **Architect FastAPI Server** — Shares one `PersistentClient` & `ProjectWatcher` via `p1.api`, exposes `POST /context` and `POST /ask`, and enables the `Ask & Retrieve` dashboard tab. |
| `p2/tests/__init__.py` | Part 2 test package marker. |
| `p2/tests/test_p2_rag.py` | Tests hybrid retrieval, call-site recall (`where is parse_args used?`), anti-hallucination traps, remote URL blocking, and FastAPI `/context` + `/ask` endpoints. |

#### Part 2 Usage & RAG Endpoints

```bash
# Start Part 2 stage (auto-pulls qwen2.5:3b on first run if needed)
make p2

# Retrieve top-k chunks via hybrid Dense + BM25 search
curl -s -X POST http://localhost:8000/context \
  -H 'Content-Type: application/json' \
  -d '{"query":"where is parse_args used?","k":4}' | jq

# Ask a grounded question using local qwen2.5:3b + verified index facts
curl -s -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"explain how NoteService.search works","k":5}' | jq
```

### Part 3 — Autonomous Patch Generation, Application & Rollback Loop (`p3/`)

| File | Role & Behavior |
|---|---|
| `p3/__init__.py` | Package marker for Part 3 (`p1 <- p2 <- p3`). |
| `p3/docker-compose.yml` | Container orchestration for `ollama` (`ollama_data` volume) and `architect` (`chroma_data` volume outside `/workspace`). |
| `p3/entrypoint.sh` | Uvicorn factory & stage dispatcher (`p1`, `p2`, `p3`). |
| `p3/schemas.py` | Pydantic v2 schemas (`PatchRequest`, `PatchProposal`, `FilePatchOp`, `AttemptRecord`, `PatchResponse`) enforcing structured JSON `{summary, files: [{path, op, content}]}`. |
| `p3/sanity.py` | **6 Pre-Write Hard Sanity Refusals (`validate_patch_sanity`)** — Blocks (1) leaked retrieval/prompt markers & markdown fences, (2) `create` on existing files / `modify` or `delete` on missing files / traversal, (3) empty/`"None"`/`"null"` replacements, (4) AST-detected stub functions (`pass`, `...`, `return None`, `NotImplementedError`), (5) `>60%` shrinkage on existing files, and (6) touching `>3` or `0` files. |
| `p3/atomic.py` | **Snapshot & Atomic Disk Layer (`SnapshotManager`, `apply_patch_atomically`)** — Captures baseline SHA-256 manifests and raw file bytes before writing, stages all writes to `<path>.ioc.tmp` + `fsync()`, commits atomically via `os.replace()`, and verifies exact byte-for-byte rollback on failure. |
| `p3/validator.py` | **Configurable `ioc.config.yml` Validator (`run_validation`)** — Loads `validation_command` and `timeout_seconds`, expands `{files}` safely with `shlex.quote`, runs compile/test hooks, and kills timed-out process groups cleanly. |
| `p3/generator.py` | **JSON Patch Generator (`PatchGenerator`)** — Loads complete current contents of top candidate files plus workspace symbol inventory and calls `qwen2.5-coder:3b` in structured JSON mode, feeding prior attempt errors into retries. |
| `p3/loop.py` | **3-Iteration Self-Correction Loop (`PatchLoopService`)** — Pauses `ProjectWatcher` during speculative runs, retries up to 3 attempts restoring clean baseline between failures, silently syncs touched files into `IndexStore` on green validation, or verifies byte-for-byte rollback after 3 failures. |
| `p3/app.py` | **Full Architect FastAPI App (`create_p3_app`, `attach_p3_routes`)** — Combines Parts 1, 2, and 3 on one process-wide `PersistentClient` and exposes `POST /patch`. |
| `p3/tests/__init__.py` | Part 3 test package marker. |
| `p3/tests/test_p3_patch_loop.py` | Tests all 6 sanity refusals, atomic `*.ioc.tmp` writes, 2-attempt compiler self-correction + silent reindex, 3-attempt SHA-256 byte-for-byte rollback, and validator timeout protection. |

#### Part 3 Usage & Patch Loop Endpoint

```bash
# Start full stack (Parts 1 + 2 + 3, auto-pulling missing local 3B models)
make up

# Run an autonomous generate -> sanity -> atomic apply -> validate patch loop
curl -s -X POST http://localhost:8000/patch \
  -H 'Content-Type: application/json' \
  -d '{"intent":"add a function whisper(name: str) -> str in main.py that returns greet(name) in lowercase","k":5,"max_attempts":3}' | jq
```

### Bonus Part (`bonus/`)

The Bonus stack layers five local-only developer experience and autonomous operations features on top of `p1`, `p2`, and `p3` using a single shared ChromaDB `PersistentClient` and local `Ollama`:

1. **Manual Re-Index (`POST /reindex`)** — Triggers an on-demand full workspace sync, refreshes the watcher baseline, broadcasts a `synced` SSE event, and returns exact added/updated/relocated/deleted/unchanged chunk counts.
2. **Dry-Run Unified Diff Mode (`POST /patch/dry-run` & `dry_run=true`)** — Runs patch generation and all 6 sanity checks, then computes colorizable unified diffs (`difflib.unified_diff`) with addition/deletion counts without touching a single byte on disk.
3. **Auto Git Commit with LLM Message (`auto_commit=true`)** — Initializes a local workspace Git repo if needed, generates a concise conventional commit message via local `Ollama`, and commits validated patches automatically.
4. **Docker SDK Crash-Watcher (`DockerCrashWatcher`)** — Tails logs from a target container (`ioc-demo-target` via read-only `/var/run/docker.sock`) for Python tracebacks/exceptions, debounces triggers, and launches the autonomous patch loop to self-heal crashes.
5. **Richer SSE & Diff Dashboard (`GET /patch/events`)** — Streams real-time patch-loop stage progress (`started`, `generating`, `sanity_check`, `applying`, `validating`, `committing`, `committed`/`rolled_back`) alongside unified diff previews, manual re-index, auto-commit toggle, and Docker watcher controls.

| File | Role & Behavior |
|---|---|
| `bonus/__init__.py` | Package marker for the Bonus extensions (`p1 <- p2 <- p3 <- bonus`). |
| `bonus/docker-compose.yml` | Extended Compose stack running `ollama`, `demo-target` (`ioc-demo-target`), and `architect` (`IOC_STAGE=bonus`, `IOC_WATCH_CONTAINER=ioc-demo-target`, read-only Docker socket mount). |
| `bonus/schemas.py` | Pydantic v2 models (`ReindexResponse`, `FileDiffItem`, `DryRunRequest`, `DryRunResponse`, `GitCommitResult`, `BonusPatchRequest`, `BonusPatchResponse`, `DockerWatcherStatus`). |
| `bonus/diff_utils.py` | Side-effect-free `compute_patch_diffs()` generating unified diffs and line addition/deletion counts for create, modify, and delete operations. |
| `bonus/git_commit.py` | `GitAutoCommitter` initializing the runtime workspace repo if needed, drafting a conventional commit message with local `Ollama` (with deterministic fallback), and committing touched files. |
| `bonus/docker_watcher.py` | `DockerCrashWatcher` monitoring target container logs via the Docker SDK with cooldown debouncing and graceful degradation when Docker is unavailable. |
| `bonus/patch_events.py` | Thread-safe `PatchEventHub` fanning out live patch-loop stage transitions over SSE. |
| `bonus/app.py` | `create_bonus_app` & `attach_bonus_routes` mounting `p1`, `p2`, `p3`, and all bonus HTTP/SSE endpoints on one shared runtime. |
| `bonus/demo_target.py` | Periodic runner executing `/workspace/main.py` inside `ioc-demo-target` and logging output/tracebacks for crash-watcher demos. |
| `bonus/tests/__init__.py` | Bonus test package marker. |
| `bonus/tests/test_bonus.py` | Automated pytest coverage for `/reindex`, `/patch/dry-run`, `/patch/bonus` + `auto_commit`, `PatchEventHub` SSE events, and `DockerCrashWatcher`. |

#### Bonus Usage & Endpoints

```bash
# Start the Bonus stack (ollama + demo-target + architect in IOC_STAGE=bonus)
make bonus

# Follow logs or tear down the Bonus stack
make bonus-logs
make bonus-down

# Trigger an on-demand workspace re-index
curl -s -X POST http://localhost:8000/reindex | jq

# Preview a patch as a unified diff without modifying disk
curl -s -X POST http://localhost:8000/patch/dry-run \
  -H 'Content-Type: application/json' \
  -d '{"intent":"add a function whisper(name: str) -> str in main.py","k":5}' | jq

# Run the bonus patch loop with auto Git commit enabled
curl -s -X POST http://localhost:8000/patch/bonus \
  -H 'Content-Type: application/json' \
  -d '{"intent":"add a function whisper(name: str) -> str in main.py","k":5,"max_attempts":3,"auto_commit":true}' | jq

# Inspect or control the Docker crash-watcher
curl -s http://localhost:8000/docker/status | jq
curl -s -X POST http://localhost:8000/docker/start | jq
curl -s -X POST http://localhost:8000/docker/stop | jq
curl -s -X POST http://localhost:8000/docker/simulate-crash \
  -H 'Content-Type: application/json' \
  -d '{"log":"Traceback (most recent call last):\n  File \"/workspace/main.py\", line 1\nNameError: name '\''x'\'' is not defined"}' | jq
```

- `POST /reindex` — Force immediate incremental workspace sync and emit a `synced` SSE event.
- `POST /patch/dry-run` — Generate, sanity-check, and return unified diffs with zero disk writes.
- `POST /patch/bonus` — Full patch loop with optional `dry_run`, `auto_commit`, unified diffs, and live SSE progress.
- `GET /patch/events` — Live Server-Sent Events (`text/event-stream`) stream of patch-loop stage progress.
- `GET /docker/status`, `POST /docker/start`, `POST /docker/stop`, `POST /docker/simulate-crash` — Docker crash-watcher status, lifecycle controls, and crash simulation.
