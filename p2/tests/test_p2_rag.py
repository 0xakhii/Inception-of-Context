"""Tests for Part 2 hybrid retrieval, symbol facts, Ollama URL guard, and HTTP API."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from p1.store import IndexStore
from p2.app import create_p2_app
from p2.facts import build_deterministic_guard_answer, resolve_index_facts
from p2.ollama_client import validate_local_ollama_url
from p2.retriever import HybridRetriever


class _FakeLocalOllama:
    """Deterministic local LLM stub so API tests run fast without waiting on inference."""

    def __init__(self, canned_answer: str = "NoteService.search filters notes in notes/service.py:31.") -> None:
        self.canned_answer = canned_answer
        self.calls: list[dict] = []

    def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> str:
        self.calls.append({"model": model, "messages": messages, **kwargs})
        return self.canned_answer


def _setup_demo_store(tmp_path: Path) -> tuple[Path, Path, IndexStore]:
    seed = Path(__file__).resolve().parents[1].parent / "p1" / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)
    store = IndexStore(chroma_dir=chroma)
    store.sync_workspace(workspace)
    return workspace, chroma, store


def test_hybrid_retriever_exact_symbol_and_call_site(tmp_path: Path) -> None:
    _, _, store = _setup_demo_store(tmp_path)
    retriever = HybridRetriever(store)

    search_hits = retriever.retrieve("explain how NoteService.search works", k=3)
    assert search_hits
    assert search_hits[0]["qualname"] == "NoteService.search"

    usage_hits = retriever.retrieve("where is parse_args used?", k=4)
    paths_and_syms = {(h["file_path"], h["qualname"]) for h in usage_hits}
    assert ("notes/cli.py", "parse_args") in paths_and_syms
    assert ("main.py", "main") in paths_and_syms


def test_facts_pre_resolver_inventories_and_missing_symbols(tmp_path: Path) -> None:
    _, _, store = _setup_demo_store(tmp_path)

    missing_sym = resolve_index_facts("is there a function called authenticate?", store)
    assert missing_sym.is_existence_query is True
    assert "authenticate" in missing_sym.absent_symbols
    guard = build_deterministic_guard_answer("is there a function called authenticate?", missing_sym)
    assert guard is not None and "authenticate" in guard and "No" in guard

    missing_method_on_class = resolve_index_facts(
        "does NoteService have a method called delete_all?", store
    )
    guard_method = build_deterministic_guard_answer(
        "does NoteService have a method called delete_all?", missing_method_on_class
    )
    assert guard_method is not None and "delete_all" in guard_method

    inv = resolve_index_facts("what functions exist in main.py?", store)
    assert inv.is_inventory_query is True
    assert inv.mentioned_files == ["main.py"]
    assert [s["qualname"] for s in inv.file_inventories["main.py"]] == ["greet", "farewell", "main"]

    missing_file = resolve_index_facts("what functions exist in auth.py?", store)
    assert missing_file.missing_files == ["auth.py"]
    guard_file = build_deterministic_guard_answer("what functions exist in auth.py?", missing_file)
    assert guard_file is not None and "auth.py" in guard_file


def test_ollama_client_blocks_remote_urls() -> None:
    assert validate_local_ollama_url("http://ollama:11434/") == "http://ollama:11434"
    assert validate_local_ollama_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert validate_local_ollama_url("http://localhost:11434") == "http://localhost:11434"

    for remote in (
        "https://api.openai.com/v1",
        "https://api.anthropic.com",
        "http://evil.example.com:11434",
    ):
        with pytest.raises(ValueError):
            validate_local_ollama_url(remote)


def test_p2_api_context_and_ask_truthfulness(tmp_path: Path) -> None:
    seed = Path(__file__).resolve().parents[1].parent / "p1" / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)

    fake_llm = _FakeLocalOllama()
    app = create_p2_app(
        stage="p2",
        target_dir=workspace,
        chroma_dir=chroma,
        watch=False,
        ollama_client=fake_llm,  # type: ignore[arg-type]
    )

    with TestClient(app) as client:
        st = client.get("/status").json()
        assert st["stage"] == "p2"
        assert st["chunks_indexed"] == 38

        # /context supports both query and intent payloads.
        ctx1 = client.post("/context", json={"query": "by_tag", "k": 3})
        assert ctx1.status_code == 200
        assert ctx1.json()["chunks"][0]["qualname"] == "NoteService.by_tag"

        ctx2 = client.post("/context", json={"intent": "Note dataclass fields", "k": 2})
        assert ctx2.status_code == 200
        assert len(ctx2.json()["chunks"]) == 2

        # Existence trap short-circuits truthfully without letting LLM hallucinate.
        fake_bad_llm = _FakeLocalOllama(canned_answer="Yes, authenticate() is in auth.py!")
        app.state.rag.llm = fake_bad_llm  # type: ignore[assignment]
        trap = client.post("/ask", json={"query": "is there a function called authenticate?", "k": 5})
        assert trap.status_code == 200
        assert "No" in trap.json()["answer"]
        assert "authenticate" in trap.json()["answer"]
        assert len(fake_bad_llm.calls) == 0

        # Hallucinated inventory check falls back to verified exact AST inventory.
        fake_hallucinator = _FakeLocalOllama(
            canned_answer="In main.py, the functions are `greet`, `farewell`, `main`, and `magic_fake()`."
        )
        app.state.rag.llm = fake_hallucinator  # type: ignore[assignment]
        inv_resp = client.post("/ask", json={"query": "what functions exist in main.py?", "k": 5})
        assert inv_resp.status_code == 200
        inv_ans = inv_resp.json()["answer"]
        assert "magic_fake" not in inv_ans
        assert "greet" in inv_ans and "farewell" in inv_ans and "main" in inv_ans

        # Normal grounded Q&A invokes local LLM with verified facts and retrieved chunks.
        app.state.rag.llm = fake_llm  # type: ignore[assignment]
        ask_resp = client.post(
            "/ask",
            json={"query": "explain how NoteService.search works", "k": 5, "session_id": "abc12345"},
        )
        assert ask_resp.status_code == 200
        payload = ask_resp.json()
        assert payload["session_id"] == "abc12345"
        assert "NoteService.search" in payload["answer"]
        assert len(payload["sources"]) == 5
        assert "[VERIFIED INDEX FACTS]" in fake_llm.calls[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "query, hallucinated",
    [
        ("what functions exist in notes/service.py?", "NoteService has fake_xyz and NopeThing."),
        ("what classes exist in notes/service.py?", "The class NoteService also contains Phantom."),
        ("what functions exist in main.py?", "In main.py, the functions are greet, farewell, main, and magic_fake()."),
        ("what functions exist in notes/nope.py?", "fake_xyz and NopeThing are in notes/nope.py."),
        ("is there a function called fake_xyz?", "Yes, fake_xyz is defined in notes/service.py."),
    ],
)
def test_ask_never_returns_invented_symbols(tmp_path: Path, query: str, hallucinated: str) -> None:
    """Any inventory/existence answer must be replaced by verified index facts."""
    _, _, store = _setup_demo_store(tmp_path)
    app = create_p2_app(
        stage="p2",
        target_dir=tmp_path / "workspace",
        chroma_dir=tmp_path / "chroma",
        watch=False,
        ollama_client=_FakeLocalOllama(hallucinated),  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        resp = client.post("/ask", json={"query": query, "k": 5})
        assert resp.status_code == 200
        answer = resp.json()["answer"]
        # The invented name may only appear inside a denial ("no such symbol"), never
        # as an assertion that it exists.
        for token in ("fake_xyz", "NopeThing", "Phantom", "magic_fake"):
            if token in answer:
                assert "no" in answer.lower(), f"hallucinated {token!r} asserted as present: {answer!r}"


def test_ask_keeps_correct_inventory_answer_unchanged(tmp_path: Path) -> None:
    """A truthful answer that names only real symbols must not be replaced."""
    _, _, store = _setup_demo_store(tmp_path)
    truthful = (
        "NoteService defines __init__, create, find, search, by_tag, and remove methods."
    )
    app = create_p2_app(
        stage="p2",
        target_dir=tmp_path / "workspace",
        chroma_dir=tmp_path / "chroma",
        watch=False,
        ollama_client=_FakeLocalOllama(truthful),  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        resp = client.post("/ask", json={"query": "what functions exist in notes/service.py?", "k": 5})
        assert resp.status_code == 200
        answer = resp.json()["answer"]
        # No invented names, and the real symbols are still named.
        assert "NoteService" in answer
        assert "magic_fake" not in answer
        assert "fake_xyz" not in answer
