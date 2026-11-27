"""Tests for Part 3 sanity checks, atomic writes, validator timeouts, and rollback loop."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from p1.store import IndexStore
from p2.retriever import HybridRetriever
from p3.app import create_p3_app
from p3.atomic import SnapshotManager, apply_patch_atomically, compute_workspace_manifest
from p3.generator import PatchGenerator
from p3.loop import PatchLoopService
from p3.sanity import validate_patch_sanity
from p3.schemas import FilePatchOp, PatchProposal
from p3.validator import run_validation


class _ScriptedCoderOllama:
    """Returns scripted JSON responses across retry attempts and records prompts."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> str:
        self.calls.append(messages)
        if not self._responses:
            raise RuntimeError("No scripted responses left")
        return self._responses.pop(0)


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, IndexStore]:
    seed = Path(__file__).resolve().parents[1].parent / "p1" / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)
    store = IndexStore(chroma_dir=chroma)
    store.sync_workspace(workspace)
    return workspace, chroma, store


def test_all_six_sanity_refusals(tmp_path: Path) -> None:
    workspace, _, _ = _setup_workspace(tmp_path)
    main_content = (workspace / "main.py").read_text(encoding="utf-8")

    # 1. Leaked retrieval marker or markdown fence.
    p1 = PatchProposal(
        summary="leak marker",
        files=[FilePatchOp(path="main.py", op="modify", content="<<<IOC_FILE:main.py>>>\n" + main_content)],
    )
    res1 = validate_patch_sanity(p1, workspace)
    assert res1.ok is False and any("marker" in r.lower() for r in res1.reasons)

    p1_fence = PatchProposal(
        summary="leak fence",
        files=[FilePatchOp(path="main.py", op="modify", content="```python\n" + main_content + "\n```")],
    )
    assert validate_patch_sanity(p1_fence, workspace).ok is False

    # 2. Create on existing file, modify missing file, path traversal.
    p2_exists = PatchProposal(
        summary="create existing",
        files=[FilePatchOp(path="main.py", op="create", content=main_content)],
    )
    assert validate_patch_sanity(p2_exists, workspace).ok is False

    p2_missing = PatchProposal(
        summary="modify missing",
        files=[FilePatchOp(path="does_not_exist.py", op="modify", content="def ok():\n    return 1\n")],
    )
    assert validate_patch_sanity(p2_missing, workspace).ok is False

    p2_escape = PatchProposal(
        summary="escape root",
        files=[FilePatchOp(path="../escape.py", op="create", content="def ok():\n    return 1\n")],
    )
    assert validate_patch_sanity(p2_escape, workspace).ok is False

    # 3. Replacing non-empty file with "", "None", or "null".
    for bad_val in ("", "None", "null"):
        p3 = PatchProposal(
            summary="empty replace",
            files=[FilePatchOp(path="main.py", op="modify", content=bad_val)],
        )
        assert validate_patch_sanity(p3, workspace).ok is False

    # 4. Stub-only function bodies (pass, ..., return None, docstring+pass, NotImplementedError).
    for stub_body in (
        "def helper(x: int) -> int:\n    pass\n",
        "def helper(x: int) -> int:\n    ...\n",
        "def helper(x: int) -> None:\n    return None\n",
        'def helper(x: int) -> int:\n    """Doc."""\n    pass\n',
        "def helper(x: int) -> int:\n    raise NotImplementedError()\n",
    ):
        p4 = PatchProposal(
            summary="stub",
            files=[FilePatchOp(path="main.py", op="modify", content=main_content + "\n" + stub_body)],
        )
        res4 = validate_patch_sanity(p4, workspace)
        assert res4.ok is False and any("Stub" in r for r in res4.reasons)

    # 5. >60% shrinkage of an existing file.
    p5 = PatchProposal(
        summary="shrink",
        files=[FilePatchOp(path="main.py", op="modify", content="def greet(n):\n    return n\n")],
    )
    res5 = validate_patch_sanity(p5, workspace)
    assert res5.ok is False and any("shrinks" in r for r in res5.reasons)

    # 6. Touching >3 files or 0 files.
    p6_many = PatchProposal(
        summary="too many",
        files=[
            FilePatchOp(path="a.py", op="create", content="def a():\n    return 1\n"),
            FilePatchOp(path="b.py", op="create", content="def b():\n    return 2\n"),
            FilePatchOp(path="c.py", op="create", content="def c():\n    return 3\n"),
            FilePatchOp(path="d.py", op="create", content="def d():\n    return 4\n"),
        ],
    )
    res6 = validate_patch_sanity(p6_many, workspace)
    assert res6.ok is False and any("hard limit of 3" in r for r in res6.reasons)

    p6_empty = PatchProposal(summary="none", files=[])
    assert validate_patch_sanity(p6_empty, workspace).ok is False


def test_atomic_apply_and_snapshot_restore_leave_no_temp_files(tmp_path: Path) -> None:
    workspace, _, store = _setup_workspace(tmp_path)
    snap = SnapshotManager(workspace, exclude_paths=[store.chroma_dir])

    proposal = PatchProposal(
        summary="create nested module and delete readme",
        files=[
            FilePatchOp(path="extra_pkg/helper.py", op="create", content="def double(x: int) -> int:\n    return x * 2\n"),
            FilePatchOp(path="README.md", op="delete", content=""),
        ],
    )
    apply_patch_atomically(proposal, workspace, snapshot=snap)
    assert (workspace / "extra_pkg" / "helper.py").is_file()
    assert not (workspace / "README.md").exists()
    assert list(workspace.rglob("*.ioc.tmp")) == []

    snap.restore()
    assert not (workspace / "extra_pkg").exists()
    assert (workspace / "README.md").is_file()
    assert snap.verify_manifest() is True


def test_self_correction_loop_commits_and_silently_reindexes(tmp_path: Path) -> None:
    workspace, _, store = _setup_workspace(tmp_path)
    main_content = (workspace / "main.py").read_text(encoding="utf-8")

    bad_syntax_patch = json.dumps(
        {
            "summary": "broken syntax whisper",
            "files": [
                {
                    "path": "main.py",
                    "op": "modify",
                    "content": main_content + "\ndef whisper(name: str) -> str\n    return greet(name).lower()\n",
                }
            ],
        }
    )
    fixed_patch = json.dumps(
        {
            "summary": "add whisper helper to main.py",
            "files": [
                {
                    "path": "main.py",
                    "op": "modify",
                    "content": main_content + "\ndef whisper(name: str) -> str:\n    return greet(name).lower()\n",
                }
            ],
        }
    )

    llm = _ScriptedCoderOllama([bad_syntax_patch, fixed_patch])
    retriever = HybridRetriever(store)
    generator = PatchGenerator(workspace, store, retriever, llm)  # type: ignore[arg-type]
    loop = PatchLoopService(workspace, store, generator)

    result = loop.run("add whisper(name) to main.py", k=5, max_attempts=3)
    assert result["status"] == "COMMITTED"
    assert len(result["attempts"]) == 2
    assert result["attempts"][0].outcome == "validation_failed"
    assert result["attempts"][1].outcome == "committed"
    # Second prompt received the exact SyntaxError from Attempt 1.
    assert "SyntaxError" in llm.calls[1][1]["content"]
    # Silent incremental reindex added whisper() into ChromaDB.
    assert any(c["qualname"] == "whisper" for c in store.get_file_chunks("main.py"))
    assert store.count() == 39


def test_three_failures_trigger_exact_byte_for_byte_rollback(tmp_path: Path) -> None:
    workspace, _, store = _setup_workspace(tmp_path)
    pre_manifest = compute_workspace_manifest(workspace, exclude_paths=[store.chroma_dir])
    main_content = (workspace / "main.py").read_text(encoding="utf-8")

    # Attempt 1: creates a brand-new file + breaks existing greet() -> fails unittest!
    attempt1 = json.dumps(
        {
            "summary": "create orphan and break greet",
            "files": [
                {"path": "newdir/orphan.py", "op": "create", "content": "def helper() -> int:\n    return 42\n"},
                {
                    "path": "main.py",
                    "op": "modify",
                    "content": main_content.replace("Hello, {name}!", "WRONG, {name}!"),
                },
            ],
        }
    )
    # Attempt 2: refused by sanity check (stub function).
    attempt2 = json.dumps(
        {
            "summary": "stub attempt",
            "files": [
                {
                    "path": "main.py",
                    "op": "modify",
                    "content": main_content + "\ndef broken_stub() -> int:\n    pass\n",
                }
            ],
        }
    )
    # Attempt 3: fails py_compile due to SyntaxError.
    attempt3 = json.dumps(
        {
            "summary": "syntax fail",
            "files": [
                {
                    "path": "main.py",
                    "op": "modify",
                    "content": main_content + "\ndef broken_syntax( -> None:\n    return 1\n",
                }
            ],
        }
    )

    llm = _ScriptedCoderOllama([attempt1, attempt2, attempt3])
    app = create_p3_app(
        stage="p3",
        target_dir=workspace,
        chroma_dir=tmp_path / "chroma_api",
        watch=False,
        ollama_client=llm,  # type: ignore[arg-type]
    )

    with TestClient(app) as client:
        resp = client.post("/patch", json={"intent": "break things", "k": 5, "max_attempts": 3})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ROLLED_BACK"
        assert body["rollback_verified"] is True
        assert [a["outcome"] for a in body["attempts"]] == [
            "validation_failed",
            "sanity_refused",
            "validation_failed",
        ]

    # Exact SHA-256 byte-for-byte workspace equality + zero leftovers.
    assert not (workspace / "newdir").exists()
    assert compute_workspace_manifest(workspace, exclude_paths=[store.chroma_dir]) == pre_manifest


def test_validator_timeout_kills_hung_command(tmp_path: Path) -> None:
    workspace, _, _ = _setup_workspace(tmp_path)
    (workspace / "ioc.config.yml").write_text(
        "validation_command: \"python -c 'import time; time.sleep(5)'\"\ntimeout_seconds: 1\n",
        encoding="utf-8",
    )
    patch = PatchProposal(
        summary="noop",
        files=[FilePatchOp(path="main.py", op="modify", content=(workspace / "main.py").read_text(encoding="utf-8"))],
    )
    outcome = run_validation(workspace, patch)
    assert outcome.passed is False
    assert outcome.exit_code == 124
    assert "timed out" in outcome.output
