"""Integration tests for p1.store incremental hashing, embeddings, and deletions."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from p1.store import IndexStore, get_default_embedder, get_shared_chroma_client


class _CountingEmbedder:
    """Wraps the real ONNX all-MiniLM-L6-v2 embedder to count embedding calls."""

    def __init__(self) -> None:
        self._inner = get_default_embedder()
        self.batch_calls = 0
        self.embedded_texts = 0

    def __call__(self, input: list[str]) -> list[Any]:
        self.batch_calls += 1
        self.embedded_texts += len(input)
        return self._inner(input)

    def name(self) -> str:
        return self._inner.name()


def test_incremental_sync_line_shift_and_deletion(tmp_path: Path) -> None:
    seed = Path(__file__).resolve().parents[1] / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)

    spy = _CountingEmbedder()
    store = IndexStore(chroma_dir=chroma, embedding_function=spy)

    # 1. Initial sync embeds all 38 logical chunks from the demo app.
    first = store.sync_workspace(workspace)
    assert first.files_scanned == 8
    assert first.chunks_added == 38
    assert first.total_chunks == 38
    assert spy.embedded_texts == 38

    # 2. Re-syncing without changes computes ZERO embeddings.
    spy.embedded_texts = 0
    second = store.sync_workspace(workspace)
    assert second.chunks_added == 0
    assert second.chunks_updated == 0
    assert second.chunks_relocated == 0
    assert second.chunks_deleted == 0
    assert second.chunks_unchanged == 38
    assert spy.embedded_texts == 0

    # 3. Modifying one method in notes/service.py embeds ONLY that 1 chunk.
    service_py = workspace / "notes" / "service.py"
    original_service = service_py.read_text(encoding="utf-8")
    service_py.write_text(
        original_service.replace(
            'return [note for note in self.storage.list_all() if clean_tag in note.tags]',
            'return sorted((n for n in self.storage.list_all() if clean_tag in n.tags), key=lambda n: n.id)',
        ),
        encoding="utf-8",
    )
    spy.embedded_texts = 0
    mod_res = store.sync_file(service_py, "notes/service.py")
    assert mod_res.updated == 1
    assert mod_res.unchanged == 7
    assert spy.embedded_texts == 1

    # 4. Inserting blank/comment lines at top of main.py updates downstream lines WITHOUT re-embedding them.
    main_py = workspace / "main.py"
    main_text = main_py.read_text(encoding="utf-8")
    main_py.write_text("# shifted line 1\n# shifted line 2\n" + main_text, encoding="utf-8")
    spy.embedded_texts = 0
    shift_res = store.sync_file(main_py, "main.py")
    assert shift_res.updated == 1  # only the <module> preamble changed content
    assert shift_res.relocated == 4  # greet, farewell, main, <module>#2 shifted cleanly
    assert spy.embedded_texts == 1

    # 5. Deleting notes/cli.py removes ONLY its 3 chunks (38 -> 35).
    (workspace / "notes" / "cli.py").unlink()
    del_summary = store.sync_workspace(workspace)
    assert del_summary.files_removed == 1
    assert del_summary.chunks_deleted == 3
    assert del_summary.total_chunks == 35
    assert store.get_file_chunks("notes/cli.py") == []


def test_persistence_shared_client_and_dense_query(tmp_path: Path) -> None:
    seed = Path(__file__).resolve().parents[1] / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)

    c1 = get_shared_chroma_client(chroma)
    c2 = get_shared_chroma_client(chroma)
    assert c1 is c2

    store1 = IndexStore(chroma_dir=chroma)
    store1.sync_workspace(workspace)

    # Second store in same process reuses persisted collection and finds search().
    store2 = IndexStore(chroma_dir=chroma)
    assert store2.count() == 38
    hits = store2.query_dense("search notes by keyword title or body", n_results=3)
    assert len(hits) == 3
    assert any(h["qualname"] == "NoteService.search" for h in hits)
    assert all(isinstance(h["similarity"], float) for h in hits)
