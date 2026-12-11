"""Bonus layer: manual re-index, dry-run diffs, auto Git commit, Docker crash watcher, SSE.

Wires the p1 + p2 + p3 runtime onto a single FastAPI application and adds the bonus
endpoints described in README.md:

  POST /reindex                incremental full workspace sync + ``synced`` SSE event
  POST /patch/dry_run|dry-run  generate + sanity-check a patch, return unified diffs (no writes)
  POST /patch/bonus            patch loop with optional dry-run / auto Git commit
  GET  /patch/events           SSE stream of patch-loop stage events
  GET  /docker/status          Docker crash-watcher status (degraded when Docker is absent)
  POST /docker/start           start the Docker crash-watcher thread
  POST /docker/stop            stop it
  POST /docker/simulate-crash  feed a synthetic crash log into the watcher

Optional bonus modules (``bonus.schemas``, ``bonus.diff_utils``, ``bonus.git_commit``,
``bonus.patch_events``, ``bonus.docker_watcher``) are imported defensively so the app
still builds when a dependency is unavailable or when Docker is not installed.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import logging
import os
import time
import traceback
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from p1.api import ArchitectRuntime, attach_p1_routes, build_runtime_from_env
from p2.app import attach_p2_routes
from p2.ollama_client import OllamaClient
from p2.retriever import HybridRetriever
from p3.app import attach_p3_routes
from p3.generator import PatchGenerator
from p3.loop import PatchLoopService
from p3.sanity import validate_patch_sanity
from p3.schemas import PatchProposal

logger = logging.getLogger("ioc.bonus.app")


# --------------------------------------------------------------------------------------
# Optional bonus-module loading (parallel agents own these modules)
# --------------------------------------------------------------------------------------


def _load_bonus_module(name: str) -> Any:
    """Import ``bonus.<name>`` without ever failing the whole app."""
    try:
        return importlib.import_module(f"bonus.{name}")
    except Exception as exc:  # pragma: no cover - depends on parallel modules
        logger.warning("bonus.%s unavailable: %s", name, exc)
        return None


_DIFF_UTILS = _load_bonus_module("diff_utils")
_GIT_COMMIT = _load_bonus_module("git_commit")
_PATCH_EVENTS = _load_bonus_module("patch_events")
_DOCKER_WATCHER = _load_bonus_module("docker_watcher")
_SCHEMAS = _load_bonus_module("schemas")


def _module_symbol(module: Any, symbol: str) -> Any:
    """Return ``module.symbol`` or ``None`` (and record the gap for diagnostics)."""
    if module is None:
        return None
    value = getattr(module, symbol, None)
    if value is None:
        logger.warning("bonus.%s is missing required symbol %r", getattr(module, "__name__", "?"), symbol)
    return value


# --------------------------------------------------------------------------------------
# Structural helpers (defensive against parallel-module shape changes)
# --------------------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dump(value: Any) -> Any:
    """Convert pydantic models / dataclasses / mappings into JSON-safe data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Mapping):
        return {str(key): _dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_dump(item) for item in value]
    return str(value)


def _field(value: Any, *names: str, default: Any = None) -> Any:
    """Read the first present attribute/key from a mapping, model, or dataclass."""
    if value is None:
        return default
    for name in names:
        if isinstance(value, Mapping):
            if name in value and value[name] is not None:
                return value[name]
        else:
            try:
                if hasattr(value, name):
                    item = getattr(value, name)
                    if item is not None:
                        return item
            except Exception:
                continue
    return default


def _int_field(value: Any, *names: str, default: int = 0) -> int:
    try:
        return int(_field(value, *names, default=None) or 0)
    except (TypeError, ValueError):
        return default


def _instantiate(cls: type, positional: Sequence[Any], keyword_map: Mapping[str, Any]) -> Any:
    """Construct ``cls`` without ever passing the same argument positionally and by keyword.

    The keyword map is authoritative for the parameter names it contains. Positional
    values fill only the leading positional-or-keyword parameters that are NOT in the
    map, in signature order. This avoids ``TypeError: multiple values for argument``
    and lets callers pass a full positional list plus a partial keyword map.
    """
    sig = inspect.signature(cls)
    covered = {name for name, value in keyword_map.items() if value is not None}
    positional_iter = iter(positional)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if name in covered:
            kwargs[name] = keyword_map[name]
            continue
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            try:
                args.append(next(positional_iter))
            except StopIteration:
                if param.default is inspect.Parameter.empty:
                    raise TypeError(f"missing required argument '{name}' for {cls.__name__}")
                continue
        elif param.kind is inspect.Parameter.VAR_POSITIONAL:
            # Absorb any leftover positionals into *args.
            try:
                leftover = list(positional_iter)
            except StopIteration:
                leftover = []
            args.extend(leftover)
        elif param.default is inspect.Parameter.empty:
            raise TypeError(f"missing required argument '{name}' for {cls.__name__}")
    return cls(*args, **kwargs)


def _build_optional(
    factory: Any,
    positional: Sequence[Any],
    keyword_map: Mapping[str, Any],
    *,
    label: str,
) -> Any:
    if factory is None:
        return None
    try:
        return _instantiate(factory, positional, keyword_map)
    except TypeError as exc:
        logger.warning("Could not construct %s (%s); continuing without it", label, exc)
        return None
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not construct %s: %s", label, exc)
        return None


def _call_method(obj: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    """Call ``obj.method_name`` tolerating optional arguments; never raises."""
    method = getattr(obj, method_name, None)
    if method is None or not callable(method):
        return None
    try:
        return method(*args, **kwargs)
    except TypeError:
        try:
            return method()
        except TypeError:
            try:
                return method(**kwargs)
            except Exception as exc:
                return {"error": f"{method_name} failed: {exc}"}
        except Exception as exc:
            return {"error": f"{method_name} failed: {exc}"}
    except Exception as exc:
        return {"error": f"{method_name} failed: {exc}"}


_HUB_STAGE_MAP: dict[str, str] = {
    "generated": "sanity_check",
    "dry_run_failed": "dry_run",
    "dry_run_refused": "dry_run",
    "commit": "committing",
    "commit_failed": "committing",
}


def _publish_payload(hub: Any, payload: Mapping[str, Any]) -> bool:
    """Publish ``payload`` to an event hub using whichever signature it exposes.

    Supports the classic p1 ``EventHub`` (keyword-only action/file_path/...) and the
    bonus ``PatchEventHub`` (keyword-only stage/intent/attempt/ok/message/extra).
    """
    if hub is None:
        return False
    publish = getattr(hub, "publish", None)
    if not callable(publish):
        return False
    try:
        params = list(inspect.signature(publish).parameters.values())
    except (TypeError, ValueError):
        params = []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        try:
            publish(**dict(payload))
            return True
        except Exception:
            pass

    stage = str(payload.get("stage") or payload.get("event") or "patch")
    intent = str(payload.get("intent") or payload.get("file_path") or "*")

    # Bonus PatchEventHub: stage + intent (+ optional attempt/ok/message/extra).
    if any(p.name == "stage" for p in params) and any(p.name == "intent" for p in params):
        # PatchEventHub only accepts a closed stage vocabulary; map the extra
        # stage names emitted by this module so events are not silently dropped.
        hub_stage = _HUB_STAGE_MAP.get(stage, stage)
        kwargs: dict[str, Any] = {
            "stage": hub_stage,
            "intent": intent,
            "attempt": int(payload.get("attempt") or 0),
            "ok": bool(payload.get("ok", payload.get("ok", True))),
            "message": str(payload.get("message") or ""),
        }
        extra: dict[str, Any] = {}
        for key in ("diff", "unified_diff", "additions", "deletions", "status", "sanity_ok", "commit", "rollback_verified"):
            if key in payload:
                extra[key] = payload[key]
        if extra:
            kwargs["extra"] = extra
        try:
            publish(**kwargs)
            return True
        except TypeError:
            pass
        except Exception as exc:
            logger.debug("PatchEventHub.publish failed: %s", exc)

    # Classic p1 EventHub: action/file_path/... plus extras in message.
    if "action" in {p.name for p in params} or not params:
        message = str(payload.get("message") or "")
        if not message:
            try:
                message = json.dumps(payload, default=str)
            except Exception:
                message = str(payload)
        try:
            publish(
                action=str(payload.get("action") or stage),
                file_path=str(payload.get("file_path") or intent),
                added=int(payload.get("added") or 0),
                updated=int(payload.get("updated") or 0),
                relocated=int(payload.get("relocated") or 0),
                deleted=int(payload.get("deleted") or 0),
                total_chunks=int(payload.get("total_chunks") or 0),
                message=message,
            )
            return True
        except TypeError:
            pass
        except Exception as exc:
            logger.debug("EventHub.publish failed: %s", exc)

    # Generic single-argument hub.
    try:
        publish(dict(payload))
        return True
    except Exception:
        return False


def _publish_index_event(hub: Any, **fields: Any) -> bool:
    """Publish an index-sync event, dropping fields the target hub signature lacks.

    p1's ``EventHub.publish`` is keyword-only with ``action/file_path/added/updated/
    relocated/deleted/total_chunks/message``; bonus hubs have a different shape.
    Unknown keys are ignored so a lifespan or /reindex never 500s on schema drift.
    """
    if hub is None:
        return False
    publish = getattr(hub, "publish", None)
    if not callable(publish):
        return False
    try:
        params = list(inspect.signature(publish).parameters.values())
    except (TypeError, ValueError):
        params = []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        try:
            publish(**fields)
            return True
        except Exception as exc:
            logger.debug("publish(varkw) failed: %s", exc)
            return False
    allowed = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    if not allowed:
        return False
    payload = {key: value for key, value in fields.items() if key in allowed}
    payload.setdefault("action", str(fields.get("action") or fields.get("stage") or "synced"))
    payload.setdefault("file_path", str(fields.get("file_path") or "*"))
    for numeric in ("added", "updated", "relocated", "deleted", "total_chunks"):
        payload.setdefault(numeric, 0)
    payload.setdefault("message", str(fields.get("message") or ""))
    try:
        publish(**payload)
        return True
    except TypeError:
        positional = [payload.get("action"), payload.get("file_path"), payload.get("added")]
        try:
            publish(*positional[: len(params)])
            return True
        except Exception as exc:
            logger.debug("positional publish failed: %s", exc)
            return False
    except Exception as exc:
        logger.debug("index publish failed: %s", exc)
        return False


def _event_payload(components: Any, **payload: Any) -> dict[str, Any]:
    """Merge a stage update with the default envelope used by SSE consumers."""
    data: dict[str, Any] = {
        "event": "patch_event",
        "stage": str(payload.pop("stage", "patch")),
        "intent": str(payload.pop("intent", "*")),
        "ok": bool(payload.pop("ok", True)),
        "timestamp": _utc_now(),
        "message": str(payload.pop("message", "")),
    }
    data.update(payload)
    return data


# --------------------------------------------------------------------------------------
# Request models (permissive: accept intent aliases and unknown extra keys)
# --------------------------------------------------------------------------------------


class _IntentRequest(BaseModel):
    """Common body for bonus patch endpoints with ``intent``/``query``/``prompt`` aliases."""

    model_config = ConfigDict(extra="allow")

    intent: str = ""
    query: str | None = None
    prompt: str | None = None
    k: int = 5
    max_attempts: int = 3

    @property
    def resolved_intent(self) -> str:
        return self.intent or self.query or self.prompt or ""


class _DryRunRequest(_IntentRequest):
    pass


class _BonusPatchRequest(_IntentRequest):
    dry_run: bool = False
    auto_commit: bool = False
    commit_message: str | None = None


class _SimulateCrashRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    log: str | None = None
    text: str | None = None
    message: str | None = None
    container: str | None = None


# --------------------------------------------------------------------------------------
# Bonus components
# --------------------------------------------------------------------------------------


class BonusComponents:
    """Container for the bonus services bound to a single runtime."""

    def __init__(
        self,
        *,
        runtime: ArchitectRuntime,
        ollama: Any,
        retriever: HybridRetriever,
        generator: PatchGenerator,
        patch_loop: PatchLoopService,
        event_hub: Any,
        git_committer: Any = None,
        docker_watcher: Any = None,
        diff_utils: Any = None,
        schemas: Any = None,
    ) -> None:
        self.runtime = runtime
        self.ollama = ollama
        self.retriever = retriever
        self.generator = generator
        self.patch_loop = patch_loop
        self.event_hub = event_hub
        self.git_committer = git_committer
        self.docker_watcher = docker_watcher
        self.diff_utils = diff_utils
        self.schemas = schemas


def _build_event_hub(runtime: ArchitectRuntime) -> tuple[Any, bool]:
    """Return ``(hub, is_bonus_hub)`` using bonus.patch_events when available."""
    cls = _module_symbol(_PATCH_EVENTS, "PatchEventHub")
    if cls is None:
        return runtime.event_hub, False
    try:
        return cls(max_history=300), True
    except TypeError:
        try:
            return cls(), True
        except Exception as exc:
            logger.warning("PatchEventHub construction failed: %s", exc)
            return runtime.event_hub, False
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("PatchEventHub unusable (%s); falling back to runtime EventHub", exc)
        return runtime.event_hub, False


def _build_git_committer(target_root: Path, ollama: Any) -> Any:
    cls = _module_symbol(_GIT_COMMIT, "GitAutoCommitter")
    if cls is None:
        return None
    # Canonical signature: (target_root, llm, git_binary, enabled). Positionals
    # cover the first two; the remaining params fall back to their defaults, so
    # no value is supplied both positionally and by keyword.
    return _build_optional(
        cls,
        [target_root, ollama],
        {
            "code_model": os.getenv("IOC_CODE_MODEL", "qwen2.5-coder:3b"),
        },
        label="GitAutoCommitter",
    )


def _build_docker_watcher(
    runtime: ArchitectRuntime,
    patch_loop: PatchLoopService,
    ollama: Any,
    event_hub: Any = None,
) -> Any:
    cls = _module_symbol(_DOCKER_WATCHER, "DockerCrashWatcher")
    if cls is None:
        return None
    container = (
        os.getenv("IOC_WATCH_CONTAINER")
        or os.getenv("DEMO_TARGET_CONTAINER")
        or "ioc-demo-target"
    )
    # Canonical signature: (container, llm, patch_loop, poll_interval, cooldown,
    # client, *, event_hub, log_stream). Positionals cover the first three; the
    # keyword-only extras go through the map without duplicating any of them.
    return _build_optional(
        cls,
        [container, ollama, patch_loop],
        {
            "event_hub": event_hub or runtime.event_hub,
        },
        label="DockerCrashWatcher",
    )


def _ensure_components(
    app: FastAPI,
    runtime: ArchitectRuntime,
    ollama_client: Any = None,
) -> BonusComponents:
    """Build (once) or reuse the bonus services attached to ``app``."""
    cached = getattr(app.state, "bonus_components", None)
    if isinstance(cached, BonusComponents):
        return cached

    llm = ollama_client or getattr(app.state, "ollama", None) or OllamaClient(
        base_url=runtime.ollama_url
    )
    retriever = HybridRetriever(runtime.store)
    num_ctx = int(os.getenv("IOC_OLLAMA_NUM_CTX", "4096"))
    generator = PatchGenerator(
        target_root=runtime.target_root,
        store=runtime.store,
        retriever=retriever,
        llm=llm,
        code_model=runtime.code_model,
        num_ctx=num_ctx,
    )
    patch_loop = PatchLoopService(
        target_root=runtime.target_root,
        store=runtime.store,
        generator=generator,
        watcher=runtime.watcher,
        event_hub=runtime.event_hub,
    )
    event_hub, _is_bonus_hub = _build_event_hub(runtime)
    git_committer = _build_git_committer(runtime.target_root, llm)
    if git_committer is None:
        # Defensive retry with the canonical positional signature.
        git_committer = _instantiate(_GIT_COMMIT and _module_symbol(_GIT_COMMIT, "GitAutoCommitter"), (runtime.target_root, llm), {})
    docker_watcher = _build_docker_watcher(runtime, patch_loop, llm, event_hub=event_hub)
    if docker_watcher is None:
        # Defensive retry with the canonical positional signature.
        docker_watcher = _instantiate(
            _module_symbol(_DOCKER_WATCHER, "DockerCrashWatcher"),
            ("ioc-demo-target", llm, patch_loop),
            {"event_hub": event_hub},
        )

    components = BonusComponents(
        runtime=runtime,
        ollama=llm,
        retriever=retriever,
        generator=generator,
        patch_loop=patch_loop,
        event_hub=event_hub,
        git_committer=git_committer,
        docker_watcher=docker_watcher,
        diff_utils=_DIFF_UTILS,
        schemas=_SCHEMAS,
    )
    app.state.bonus_components = components
    # Keep p3-facing state pointers on the bonus objects so /patch and /patch/bonus
    # share the same generator/loop object graph where possible.
    app.state.patch_generator = generator
    app.state.patch_loop = patch_loop
    app.state.retriever = retriever
    app.state.ollama = llm
    logger.info(
        "Bonus components ready (git_committer=%s docker_watcher=%s bonus_event_hub=%s)",
        components.git_committer is not None,
        components.docker_watcher is not None,
        _is_bonus_hub,
    )
    return components


def _emit(components: BonusComponents, **payload: Any) -> None:
    """Publish a patch-loop event to the bonus hub, falling back to the runtime hub."""
    envelope = _event_payload(components, **payload)
    if _publish_payload(components.event_hub, envelope):
        return
    _publish_payload(components.runtime.event_hub, envelope)


# --------------------------------------------------------------------------------------
# Diff helpers
# --------------------------------------------------------------------------------------


def _call_diff_utils(name: str, *candidates: tuple[tuple[Any, ...], dict[str, Any]]) -> Any:
    """Call a ``bonus.diff_utils`` helper trying the most plausible signatures."""
    func = getattr(_DIFF_UTILS, name, None) if _DIFF_UTILS is not None else None
    if func is None:
        return None
    last_error: Exception | None = None
    for args, kwargs in candidates:
        try:
            return func(*args, **kwargs)
        except TypeError as exc:
            last_error = exc
            continue
        except Exception as exc:  # pragma: no cover - defensive
            last_error = exc
            break
    if last_error is not None:
        logger.warning("%s failed: %s", name, last_error)
    return None


def _compute_patch_diffs(
    proposal: PatchProposal,
    target_root: Path,
) -> tuple[list[Any], str, int, int]:
    """Compute per-file diffs and a combined unified diff without touching disk."""
    raw = _call_diff_utils(
        "compute_patch_diffs",
        ((proposal, target_root), {}),
        ((proposal, Path(target_root)), {}),
        ((proposal,), {}),
        ((target_root, proposal), {}),
    )
    diffs = raw if isinstance(raw, (list, tuple)) else None
    diffs = list(diffs or [])

    additions = 0
    deletions = 0
    if diffs:
        additions, deletions = _counts_from_items(diffs)
        combined = _format_combined_diff(diffs, proposal, target_root)
    else:
        diffs = _fallback_file_diffs(proposal, target_root)
        additions, deletions = _counts_from_items(diffs)
        combined = _format_combined_diff(diffs, proposal, target_root)
    if not combined:
        combined = _fallback_combined_diff(diffs)
    return diffs, combined, additions, deletions


def _counts_from_items(items: Sequence[Any]) -> tuple[int, int]:
    additions = 0
    deletions = 0
    for item in items:
        additions += _int_field(item, "additions", "added", "added_lines", default=0)
        deletions += _int_field(item, "deletions", "removed", "removed_lines", default=0)
    return additions, deletions


def _fallback_file_diffs(proposal: PatchProposal, target_root: Path) -> list[dict[str, Any]]:
    """Minimal difflib fallback used only if bonus.diff_utils is unavailable."""
    import difflib

    items: list[dict[str, Any]] = []
    for op in proposal.files:
        abs_path = Path(target_root) / op.path
        old_lines = (
            abs_path.read_text(encoding="utf-8").splitlines(keepends=True)
            if abs_path.is_file()
            else []
        )
        new_lines = op.content.splitlines(keepends=True) if op.op != "delete" else []
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{op.path}",
                tofile=f"b/{op.path}",
                n=3,
            )
        )
        items.append(
            {
                "path": op.path,
                "op": op.op,
                "diff": "".join(diff_lines),
                "additions": sum(
                    1 for line in diff_lines if line.startswith("+") and not line.startswith("+++")
                ),
                "deletions": sum(
                    1 for line in diff_lines if line.startswith("-") and not line.startswith("---")
                ),
            }
        )
    return items


def _fallback_combined_diff(diffs: Sequence[Any]) -> str:
    chunks: list[str] = []
    for item in diffs:
        if isinstance(item, str):
            chunks.append(item)
            continue
        text = _field(item, "diff", "unified_diff", default=None)
        if text:
            chunks.append(str(text))
            continue
        path = _field(item, "path", default="unknown")
        old = _field(item, "old_content", "before", default="") or ""
        new = _field(item, "new_content", "after", default="") or ""
        import difflib

        chunks.append(
            "".join(
                difflib.unified_diff(
                    str(old).splitlines(keepends=True),
                    str(new).splitlines(keepends=True),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                    n=3,
                )
            )
        )
    return "\n".join(chunks)


def _format_combined_diff(
    diffs: Sequence[Any],
    proposal: PatchProposal | None = None,
    target_root: Path | None = None,
) -> str:
    """Format a combined diff, preferring ``bonus.diff_utils.format_combined_diff``."""
    if _DIFF_UTILS is not None:
        func = getattr(_DIFF_UTILS, "format_combined_diff", None)
        if callable(func):
            attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
                ((list(diffs),), {}),
                ((proposal,), {}),
                ((list(diffs), proposal), {}),
            ]
            for args, kwargs in attempts:
                try:
                    result = func(*args, **kwargs)
                except TypeError:
                    continue
                except Exception as exc:
                    logger.warning("format_combined_diff failed: %s", exc)
                    break
                if isinstance(result, str) and result.strip():
                    return result
    return _fallback_combined_diff(list(diffs))


# --------------------------------------------------------------------------------------
# Event-stream helpers (tolerant of PatchEventHub.subscribe shapes)
# --------------------------------------------------------------------------------------


def _to_sse_data(payload: Any) -> str:
    return json.dumps(_dump(payload), default=str)


async def _queue_items(queue: Any, request: Request) -> AsyncIterator[Any]:
    while True:
        if await request.is_disconnected():
            return
        try:
            yield await asyncio.wait_for(queue.get(), timeout=15.0)
        except asyncio.TimeoutError:
            yield ": keepalive\n\n"
            continue
        except asyncio.CancelledError:
            return
        except Exception:
            await asyncio.sleep(0.5)
            continue


async def _hub_payloads(hub: Any, request: Request) -> AsyncIterator[Any]:
    """Yield payloads from any reasonable hub.subscribe() implementation."""
    if hub is None:
        return
    subscribe = getattr(hub, "subscribe", None)
    if not callable(subscribe):
        return
    try:
        produced = subscribe()
    except TypeError:
        try:
            produced = subscribe(maxsize=256)
        except Exception:
            return
    except Exception:
        return

    # Async context manager yielding a queue (p1 EventHub / asyncio.Queue style).
    if hasattr(produced, "__aenter__"):
        try:
            async with produced as queue:
                async for item in _queue_items(queue, request):
                    yield item
            return
        except Exception:
            pass
    # Async iterator of payloads.
    if hasattr(produced, "__aiter__"):
        try:
            async for item in produced:
                yield item
            return
        except Exception:
            pass
    # Blocking queue (sync produce/consume bridge).
    if hasattr(produced, "get") and hasattr(produced, "task_done"):
        try:
            queue = produced
            while True:
                if await request.is_disconnected():
                    return
                try:
                    item = await asyncio.to_thread(queue.get)
                except Exception:
                    await asyncio.sleep(0.5)
                    continue
                yield item
            return
        except Exception:
            pass
    # Plain iterable.
    if hasattr(produced, "__iter__") and not isinstance(produced, (str, bytes)):
        try:
            for item in produced:
                yield item
            return
        except Exception:
            pass


# --------------------------------------------------------------------------------------
# Route helpers
# --------------------------------------------------------------------------------------


def _components_or_404(app: FastAPI) -> BonusComponents:
    components = getattr(app.state, "bonus_components", None)
    if not isinstance(components, BonusComponents):
        raise HTTPException(status_code=503, detail="Bonus runtime not initialized")
    return components


def _patch_proposal_dict(proposal: PatchProposal | None) -> dict[str, Any] | None:
    if proposal is None:
        return None
    return proposal.model_dump(mode="json")


def _attempt_dicts(attempts: Any) -> list[dict[str, Any]]:
    return [_dump(item) for item in (attempts or [])]


def _commit_result_dict(result: Any) -> dict[str, Any] | None:
    if result is None:
        return None
    data = _dump(result)
    if isinstance(data, dict):
        if "committed" not in data:
            data["committed"] = bool(data.get("success"))
        return data
    return {"committed": False, "result": data}


def _run_git_commit(
    components: BonusComponents,
    proposal: PatchProposal,
    loop_result: Mapping[str, Any],
) -> dict[str, Any] | None:
    committer = components.git_committer
    if committer is None:
        return {"attempted": False, "committed": False, "error": "GitAutoCommitter unavailable"}
    commit_patch = getattr(committer, "commit_patch", None)
    if not callable(commit_patch):
        return {
            "attempted": False,
            "committed": False,
            "error": "GitAutoCommitter.commit_patch unavailable",
        }
    last_error: Exception | None = None
    for args, kwargs in (
        ((proposal, list(p.path for p in proposal.files)), {}),
        ((proposal,), {}),
        ((proposal, None), {}),
        ((), {"patch": proposal, "paths": [p.path for p in proposal.files]}),
        ((), {"patch": proposal}),
    ):
        try:
            result = commit_patch(*args, **kwargs)
            return _commit_result_dict(result)
        except TypeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            last_error = exc
            break
    return {
        "attempted": True,
        "committed": False,
        "error": f"commit_patch failed: {last_error}",
    }


def _file_diff_items(diffs: Sequence[Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in diffs:
        if isinstance(item, Mapping):
            items.append(
                {
                    "path": str(_field(item, "path", "file_path", default="unknown")),
                    "op": str(_field(item, "op", "operation", default="modify")),
                    "additions": _int_field(item, "additions", "added", default=0),
                    "deletions": _int_field(item, "deletions", "removed", default=0),
                    "diff": str(_field(item, "diff", "unified_diff", default="") or ""),
                }
            )
        else:
            items.append(_dump(item))
    return items


def _diff_payload(
    components: BonusComponents,
    proposal: PatchProposal,
    *,
    intent: str,
    sanity_ok: bool,
    reasons: list[str],
    started: float,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    diffs, combined, additions, deletions = _compute_patch_diffs(
        proposal, components.runtime.target_root
    )
    payload: dict[str, Any] = {
        "status": "ok" if sanity_ok else "sanity_refused",
        "dry_run": True,
        "sanity_ok": sanity_ok,
        "sanity_reasons": reasons,
        "summary": proposal.summary,
        "intent": intent,
        "diff": combined,
        "unified_diff": combined,
        "patch_diff": combined,
        "additions": additions,
        "deletions": deletions,
        "file_diffs": _file_diff_items(diffs),
        "final_patch": _patch_proposal_dict(proposal),
        "total_chunks": components.runtime.store.count(),
        "model": components.runtime.code_model,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
        "timestamp": _utc_now(),
    }
    if extra:
        payload.update(extra)
    return payload


# --------------------------------------------------------------------------------------
# App construction
# --------------------------------------------------------------------------------------


def attach_bonus_routes(
    app: FastAPI,
    runtime: ArchitectRuntime,
    *,
    ollama_client: Any = None,
) -> None:
    """Attach every bonus route to ``app`` using a shared bonus component set."""
    components = _ensure_components(app, runtime, ollama_client)

    # ---- POST /reindex -------------------------------------------------------------
    @app.post("/reindex")
    def reindex_workspace() -> dict[str, Any]:
        started = time.perf_counter()
        summary = runtime.store.sync_workspace(runtime.target_root)
        if runtime.watcher is not None:
            refresh = getattr(runtime.watcher, "refresh_baseline", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("watcher.refresh_baseline failed: %s", exc)

        added = _int_field(summary, "chunks_added", "added")
        updated = _int_field(summary, "chunks_updated", "updated")
        relocated = _int_field(summary, "chunks_relocated", "relocated")
        deleted = _int_field(summary, "chunks_deleted", "deleted")
        unchanged = _int_field(summary, "chunks_unchanged", "unchanged")
        total_chunks = _int_field(summary, "total_chunks", default=runtime.store.count())
        files_scanned = _int_field(summary, "files_scanned", "files_indexed")
        files_removed = _int_field(summary, "files_removed", "files_deleted")
        message = (
            f"Reindex: {files_scanned} files scanned, {total_chunks} chunks indexed, "
            f"{files_removed} removed"
        )
        event_payload = {
            "event": "synced",
            "stage": "synced",
            "action": "synced",
            "file_path": "*",
            "added": added,
            "updated": updated,
            "relocated": relocated,
            "deleted": deleted,
            "unchanged": unchanged,
            "total_chunks": total_chunks,
            "files_scanned": files_scanned,
            "files_removed": files_removed,
            "message": message,
        }
        _emit(components, **event_payload)
        _publish_index_event(
            runtime.event_hub,
            action="synced",
            file_path="*",
            added=added,
            updated=updated,
            relocated=relocated,
            deleted=deleted,
            total_chunks=total_chunks,
            message=message,
        )

        response: dict[str, Any] = {
            "status": "ok",
            "added": added,
            "updated": updated,
            "relocated": relocated,
            "deleted": deleted,
            "unchanged": unchanged,
            "total_chunks": total_chunks,
            "files_scanned": files_scanned,
            "files_removed": files_removed,
            # chunk-level aliases
            "chunks_added": added,
            "chunks_updated": updated,
            "chunks_relocated": relocated,
            "chunks_deleted": deleted,
            "chunks_unchanged": unchanged,
            "files_indexed": files_scanned,
            "watcher_baseline_refreshed": bool(
                getattr(runtime.watcher, "_baseline_synced", False) if runtime.watcher else False
            ),
            "sse_event_published": True,
            "reindexed_at": _utc_now(),
            "revision": runtime.store.revision,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "message": message,
            "timestamp": _utc_now(),
        }

        # If the bonus schema exposes a ReindexResponse, prefer it when it validates;
    # on any validation failure fall back to the flat, contract-complete dict so
    # /reindex never 422s or 500s on a schema-shape change.
        response_model_cls = _module_symbol(_SCHEMAS, "ReindexResponse")
        if response_model_cls is not None:
            try:
                response = response_model_cls.model_validate(response).model_dump(mode="json")
            except Exception as exc:
                logger.debug("ReindexResponse validation skipped: %s", exc)
        flat_keys = (
            "status", "message", "files_scanned", "files_removed", "files_indexed",
            "added", "updated", "relocated", "deleted", "unchanged",
            "total_chunks", "watcher_baseline_refreshed", "sse_event_published",
            "latency_ms", "reindexed_at",
        )
        if not all(key in response for key in flat_keys):
            logger.warning("/reindex response missing contract keys; falling back to flat dict")
            response = {
                key: response.get(key, default)
                for key, default in {
                    "status": "ok",
                    "message": message,
                    "files_scanned": files_scanned,
                    "files_removed": files_removed,
                    "files_indexed": files_scanned,
                    "added": added,
                    "updated": updated,
                    "relocated": relocated,
                    "deleted": deleted,
                    "unchanged": unchanged,
                    "total_chunks": total_chunks,
                    "watcher_baseline_refreshed": False,
                    "sse_event_published": True,
                    "latency_ms": response.get("latency_ms", 0.0),
                    "reindexed_at": response.get("reindexed_at", _utc_now()),
                    "chunks_added": added,
                    "chunks_updated": updated,
                    "chunks_relocated": relocated,
                    "chunks_deleted": deleted,
                    "chunks_unchanged": unchanged,
                }.items()
            }
        return response

    def _generate_proposal(
        components: BonusComponents,
        intent: str,
        k: int,
    ) -> tuple[PatchProposal | None, str]:
        try:
            proposal = components.generator.generate(intent, k=k)
            return proposal, ""
        except Exception as exc:
            logger.warning("Patch generation failed: %s", exc)
            return None, str(exc)

    # ---- POST /patch/dry_run & /patch/dry-run --------------------------------------
    def _register_dry_run_routes() -> None:
        for path in ("/patch/dry_run", "/patch/dry-run"):
            if any(getattr(route, "path", None) == path for route in app.routes):
                continue

            @app.post(path)
            def patch_dry_run(req: _DryRunRequest) -> dict[str, Any]:
                intent = req.resolved_intent
                if not intent.strip():
                    raise HTTPException(status_code=422, detail="Missing 'intent' in request body")
                started = time.perf_counter()
                proposal, gen_error = _generate_proposal(components, intent, req.k)
                if proposal is None:
                    _emit(components, stage="dry_run_failed", intent=intent, ok=False, message=gen_error)
                    return {
                        "status": "error",
                        "dry_run": True,
                        "sanity_ok": False,
                        "sanity_reasons": [f"Patch generation failed: {gen_error}"],
                        "diff": "",
                        "additions": 0,
                        "deletions": 0,
                        "file_diffs": [],
                        "final_patch": None,
                        "attempts": [],
                        "commit": None,
                        "rollback_verified": False,
                        "error": gen_error,
                        "intent": intent,
                        "k": req.k,
                        "max_attempts": req.max_attempts,
                        "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
                    }

                sanity = validate_patch_sanity(proposal, components.runtime.target_root)
                payload = _diff_payload(
                    components,
                    proposal,
                    intent=intent,
                    sanity_ok=sanity.ok,
                    reasons=list(sanity.reasons),
                    started=started,
                    extra={
                        "k": req.k,
                        "max_attempts": req.max_attempts,
                        "attempts": [],
                        "commit": None,
                        "rollback_verified": False,
                        "auto_commit": False,
                    },
                )
                _emit(
                    components,
                    stage="dry_run" if sanity.ok else "dry_run_refused",
                    intent=intent,
                    summary=proposal.summary,
                    ok=sanity.ok,
                    message=proposal.summary,
                    additions=payload["additions"],
                    deletions=payload["deletions"],
                    diff=payload["diff"],
                )
                return payload

    _register_dry_run_routes()

    # ---- POST /patch/bonus --------------------------------------------------------
    @app.post("/patch/bonus")
    def patch_bonus(req: _BonusPatchRequest) -> dict[str, Any]:
        intent = req.resolved_intent
        if not intent.strip():
            raise HTTPException(status_code=422, detail="Missing 'intent' in request body")
        started = time.perf_counter()
        max_attempts = max(1, min(3, int(req.max_attempts)))

        _emit(
            components,
            stage="started",
            intent=intent,
            ok=True,
            message=f"bonus patch loop started (dry_run={req.dry_run}, auto_commit={req.auto_commit})",
            dry_run=bool(req.dry_run),
            auto_commit=bool(req.auto_commit),
        )

        # Dry run: generate + sanity-check + diff, never touching disk.
        if req.dry_run:
            proposal, gen_error = _generate_proposal(components, intent, req.k)
            if proposal is None:
                _emit(components, stage="dry_run_failed", intent=intent, ok=False, message=gen_error)
                return {
                    "status": "error",
                    "dry_run": True,
                    "sanity_ok": False,
                    "sanity_reasons": [f"Patch generation failed: {gen_error}"],
                    "diff": "",
                    "additions": 0,
                    "deletions": 0,
                    "file_diffs": [],
                    "final_patch": None,
                    "attempts": [],
                    "commit": None,
                    "rollback_verified": False,
                    "intent": intent,
                    "k": req.k,
                    "max_attempts": max_attempts,
                    "auto_commit": bool(req.auto_commit),
                    "total_chunks": components.runtime.store.count(),
                    "model": components.runtime.code_model,
                    "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
                    "error": gen_error,
                }
            sanity = validate_patch_sanity(proposal, components.runtime.target_root)
            payload = _diff_payload(
                components,
                proposal,
                intent=intent,
                sanity_ok=sanity.ok,
                reasons=list(sanity.reasons),
                started=started,
                extra={
                    "max_attempts": max_attempts,
                    "attempts": [],
                    "commit": None,
                    "rollback_verified": False,
                    "auto_commit": bool(req.auto_commit),
                },
            )
            _emit(
                components,
                stage="dry_run" if sanity.ok else "dry_run_refused",
                intent=intent,
                summary=proposal.summary,
                ok=sanity.ok,
                message=proposal.summary,
                additions=payload["additions"],
                deletions=payload["deletions"],
                diff=payload["diff"],
            )
            return payload

        # Real patch loop (writes only after sanity checks pass; rollback on failure).
        original_generator = components.patch_loop.generator
        emitting_generator = _EventEmittingGenerator(
            original_generator, components, intent
        )
        components.patch_loop.generator = emitting_generator
        try:
            loop_result = components.patch_loop.run(intent, k=req.k, max_attempts=max_attempts)
        finally:
            components.patch_loop.generator = original_generator

        status = str(loop_result.get("status", "ROLLED_BACK"))
        final_patch = loop_result.get("final_patch")
        proposal: PatchProposal | None = None
        if isinstance(final_patch, PatchProposal):
            proposal = final_patch
        elif isinstance(final_patch, Mapping):
            try:
                proposal = PatchProposal.model_validate(dict(final_patch))
            except Exception:
                proposal = None

        commit_result: dict[str, Any] | None = None
        if status == "COMMITTED" and req.auto_commit and proposal is not None:
            _emit(components, stage="committing", intent=intent, ok=True, message="git auto-commit requested")
            commit_result = _run_git_commit(components, proposal, loop_result)
            _emit(
                components,
                stage="commit" if commit_result and commit_result.get("committed") else "commit_failed",
                intent=intent,
                ok=bool(commit_result and commit_result.get("committed")),
                message=str((commit_result or {}).get("message") or (commit_result or {}).get("error") or ""),
                commit=commit_result,
            )

        diffs: list[Any] = []
        combined = ""
        additions = 0
        deletions = 0
        if proposal is not None:
            if status == "COMMITTED" and emitting_generator.last_diffs is not None:
                # The loop already wrote the patch to disk, so diffing now would
                # compare new content to itself; use the pre-apply snapshot.
                diffs, combined, additions, deletions = emitting_generator.last_diffs
            else:
                diffs, combined, additions, deletions = _compute_patch_diffs(
                    proposal, components.runtime.target_root
                )

        attempts = _attempt_dicts(loop_result.get("attempts"))
        rollback_verified = bool(loop_result.get("rollback_verified", False))
        if status == "COMMITTED" and commit_result and commit_result.get("committed"):
            rollback_verified = True

        response: dict[str, Any] = {
            "status": status,
            "intent": intent,
            "k": req.k,
            "max_attempts": max_attempts,
            "dry_run": False,
            "auto_commit": bool(req.auto_commit),
            "attempts": attempts,
            "final_patch": _patch_proposal_dict(proposal),
            "diff": combined,
            "unified_diff": combined,
            "patch_diff": combined,
            "additions": additions,
            "deletions": deletions,
            "file_diffs": _file_diff_items(diffs),
            "diffs": _file_diff_items(diffs),
            "commit": commit_result,
            "git_commit": commit_result,
            "commit_hash": (commit_result or {}).get("commit_hash", "") if commit_result else "",
            "rollback_verified": rollback_verified,
            "total_chunks": _field(loop_result, "total_chunks", default=components.runtime.store.count()),
            "model": _field(loop_result, "model", default=components.runtime.code_model),
            "latency_ms": _field(loop_result, "latency_ms", default=0.0),
            "summary": proposal.summary if proposal is not None else "",
            "sanity_ok": True,
            "sanity_reasons": [],
            "timestamp": _utc_now(),
        }

        # Surface why a loop refused/rolled back (sanity refusal or repeated
        # validation failure) so the dashboard and API clients get a real reason
        # instead of empty defaults. Prefer the first sanity refusal, else the
        # final attempt's error.
        attempt_list = attempts or []
        refusal = next(
            (
                str(a.get("error") or a.get("reason") or "")
                for a in attempt_list
                if "sanity refusal" in str(a.get("error") or "").lower()
            ),
            "",
        )
        if not refusal and attempt_list:
            refusal = str(
                attempt_list[-1].get("error")
                or attempt_list[-1].get("reason")
                or ""
            )
        if refusal:
            response["refused"] = status != "COMMITTED"
            response["reason"] = refusal
            response["error"] = refusal if status != "COMMITTED" else None

        _emit(
            components,
            stage="committed" if status == "COMMITTED" else "rolled_back",
            intent=intent,
            ok=status == "COMMITTED",
            summary=proposal.summary if proposal is not None else "",
            message=proposal.summary if proposal is not None else status,
            status=status,
            rollback_verified=rollback_verified,
            commit=commit_result,
            additions=additions,
            deletions=deletions,
            diff=combined,
            latency_ms=response["latency_ms"],
        )

        response_model_cls = _module_symbol(_SCHEMAS, "BonusPatchResponse")
        if response_model_cls is not None:
            try:
                response = response_model_cls.model_validate(response).model_dump(mode="json")
            except Exception as exc:
                logger.debug("BonusPatchResponse validation skipped: %s", exc)
        return response

    # ---- GET /patch/events (SSE) ---------------------------------------------------
    @app.get("/patch/events")
    async def patch_events(request: Request) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            hello = json.dumps(
                {
                    "event": "connected",
                    "stage": components.runtime.stage,
                    "chunks_indexed": components.runtime.store.count(),
                    "timestamp": _utc_now(),
                }
            )
            yield f"event: connected\ndata: {hello}\n\n"
            async for payload in _hub_payloads(components.event_hub, request):
                if await request.is_disconnected():
                    return
                if isinstance(payload, str) and payload.startswith(":"):
                    # SSE keepalive comment: forward as-is, not as a patch_event.
                    yield payload if payload.endswith("\n\n") else f"{payload}\n\n"
                    continue
                yield f"event: patch_event\ndata: {_to_sse_data(payload)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---- Docker crash-watcher controls --------------------------------------------
    def _docker_base(components: BonusComponents, **extra: Any) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": "ok",
            "ok": True,
            "timestamp": _utc_now(),
        }
        data.update(extra)
        return data

    @app.get("/docker/status")
    def docker_status() -> dict[str, Any]:
        watcher = components.docker_watcher
        if watcher is None:
            return _docker_base(
                components,
                status="unavailable",
                ok=False,
                running=False,
                docker_available=False,
                error="DockerCrashWatcher unavailable (missing bonus.docker_watcher)",
            )
        result = _call_method(watcher, "status")
        if result is None:
            return _docker_base(
                components,
                status="error",
                ok=False,
                running=False,
                error="DockerCrashWatcher.status returned no value",
            )
        data = _dump(result)
        if not isinstance(data, dict):
            data = {"status": str(data)}
        data.setdefault("status", "ok")
        data.setdefault("ok", data.get("status") in ("ok", "running", "healthy"))
        data.setdefault("running", bool(data.get("running", False)))
        data.setdefault("docker_available", True)
        data.setdefault("timestamp", _utc_now())
        return data

    @app.post("/docker/start")
    def docker_start() -> dict[str, Any]:
        watcher = components.docker_watcher
        if watcher is None:
            return _docker_base(
                components,
                status="unavailable",
                ok=False,
                running=False,
                error="DockerCrashWatcher unavailable",
            )
        result = _call_method(watcher, "start")
        data = _dump(result) if result is not None else {}
        if not isinstance(data, dict):
            data = {"status": str(data)}
        data.setdefault("status", "started" if not data.get("error") else "error")
        data.setdefault("ok", not data.get("error"))
        data.setdefault("running", True)
        data.setdefault("timestamp", _utc_now())
        return data

    @app.post("/docker/stop")
    def docker_stop() -> dict[str, Any]:
        watcher = components.docker_watcher
        if watcher is None:
            return _docker_base(
                components,
                status="unavailable",
                ok=False,
                running=False,
                error="DockerCrashWatcher unavailable",
            )
        result = _call_method(watcher, "stop")
        data = _dump(result) if result is not None else {}
        if not isinstance(data, dict):
            data = {"status": str(data)}
        data.setdefault("status", "stopped" if not data.get("error") else "error")
        data.setdefault("ok", not data.get("error"))
        data.setdefault("running", False)
        data.setdefault("timestamp", _utc_now())
        return data

    @app.post("/docker/simulate-crash")
    def docker_simulate_crash(req: _SimulateCrashRequest) -> dict[str, Any]:
        watcher = components.docker_watcher
        log_text = req.log or req.text or req.message or ""
        if watcher is None:
            return _docker_base(
                components,
                status="unavailable",
                ok=False,
                running=False,
                error="DockerCrashWatcher unavailable",
            )
        simulate = getattr(watcher, "simulate_crash", None)
        result = None
        if callable(simulate):
            for args, kwargs in (((log_text,), {"log": log_text}), ((), {"log": log_text})):
                try:
                    result = simulate(*args, **kwargs)
                    break
                except TypeError:
                    continue
                except Exception as exc:
                    result = {"error": f"simulate_crash failed: {exc}"}
                    break
        if result is None and hasattr(watcher, "simulate_crash_async"):
            try:
                result = watcher.simulate_crash_async(log_text)
            except Exception as exc:
                result = {"error": f"simulate_crash_async failed: {exc}"}
        data = _dump(result) if result is not None else {}
        if not isinstance(data, dict):
            data = {"status": str(data)}
        data.setdefault("status", "simulated" if not data.get("error") else "error")
        data.setdefault("ok", not data.get("error"))
        data.setdefault("running", bool(data.get("running", False)))
        data.setdefault("timestamp", _utc_now())
        if log_text:
            data.setdefault("log", log_text)
        return data

    app.state.bonus_routes_attached = True


class _EventEmittingGenerator:
    """Wrap a PatchGenerator to emit ``generating``/``generated`` SSE events."""

    def __init__(self, inner: Any, components: BonusComponents, intent: str) -> None:
        self._inner = inner
        self._components = components
        self._intent = intent
        self._attempt = 0
        self.last_diffs: tuple[list[Any], str, int, int] | None = None

    def generate(self, intent: str, *, k: int = 5, prior_feedback: str = "") -> Any:
        self._attempt += 1
        _emit(
            self._components,
            stage="generating",
            intent=self._intent,
            ok=True,
            message=f"generating patch (attempt {self._attempt}, k={k})",
            attempt=self._attempt,
            k=k,
            has_feedback=bool(prior_feedback.strip()),
        )
        proposal = self._inner.generate(intent, k=k, prior_feedback=prior_feedback)
        try:
            # Capture diffs before the loop applies the patch to disk.
            self.last_diffs = _compute_patch_diffs(
                proposal, self._components.runtime.target_root
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("pre-apply diff capture failed: %s", exc)
            self.last_diffs = None
        _emit(
            self._components,
            stage="generated",
            intent=self._intent,
            ok=True,
            message=str(getattr(proposal, "summary", "") or "patch generated"),
            summary=str(getattr(proposal, "summary", "") or ""),
            attempt=self._attempt,
        )
        return proposal

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _safe_start_docker_watcher(components: BonusComponents) -> None:
    watcher = components.docker_watcher
    if watcher is None:
        return
    start = getattr(watcher, "start", None)
    if not callable(start):
        return
    try:
        start()
    except Exception as exc:
        logger.warning("DockerCrashWatcher.start failed: %s", exc)


def _safe_stop_docker_watcher(components: BonusComponents) -> None:
    watcher = components.docker_watcher
    if watcher is None:
        return
    stop = getattr(watcher, "stop", None)
    if not callable(stop):
        return
    try:
        stop()
    except Exception as exc:
        logger.warning("DockerCrashWatcher.stop failed: %s", exc)


def create_bonus_app(
    *,
    stage: str = "bonus",
    target_dir: Path | str | None = None,
    chroma_dir: Path | str | None = None,
    watch: bool = True,
    use_polling: bool | None = None,
    ollama_client: Any = None,
) -> FastAPI:
    """Create the Bonus FastAPI app sharing the p1/p2/p3 runtime plus bonus routes."""
    runtime = build_runtime_from_env(
        stage=stage or os.getenv("IOC_STAGE", "bonus"),
        target_dir=Path(target_dir) if target_dir is not None else None,
        chroma_dir=Path(chroma_dir) if chroma_dir is not None else None,
        watch=watch,
        use_polling=use_polling,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        summary = runtime.store.sync_workspace(runtime.target_root)
        runtime.event_hub.publish(
            action="synced",
            file_path="*",
            added=_int_field(summary, "chunks_added", "added"),
            updated=_int_field(summary, "chunks_updated", "updated"),
            relocated=_int_field(summary, "chunks_relocated", "relocated"),
            deleted=_int_field(summary, "chunks_deleted", "deleted"),
            total_chunks=_int_field(summary, "total_chunks", default=runtime.store.count()),
            message=(
                f"Startup sync: {_int_field(summary, 'files_scanned')} files, "
                f"{_int_field(summary, 'total_chunks')} chunks indexed"
            ),
        )
        if runtime.watcher is not None:
            runtime.watcher.start()
        components = getattr(_app.state, "bonus_components", None)
        if isinstance(components, BonusComponents):
            _safe_start_docker_watcher(components)
        try:
            yield
        finally:
            if isinstance(components, BonusComponents):
                _safe_stop_docker_watcher(components)
            if runtime.watcher is not None:
                runtime.watcher.stop()

    app = FastAPI(
        title="Inception-of-Context Architect (Bonus)",
        version="1.0.0",
        lifespan=lifespan,
    )
    attach_p1_routes(app, runtime)
    attach_p2_routes(app, runtime, ollama_client=ollama_client)
    attach_p3_routes(app, runtime, ollama_client=ollama_client)
    # Build bonus components here so the lifespan can start/stop the Docker watcher
    # thread and so attach_bonus_routes reuses the exact same object graph.
    _ensure_components(app, runtime, ollama_client)
    attach_bonus_routes(app, runtime, ollama_client=ollama_client)
    return app


__all__ = ["create_bonus_app", "attach_bonus_routes", "BonusComponents"]