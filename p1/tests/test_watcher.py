"""Integration tests for p1.watcher incremental sync, exclusions, and pause safety."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from p1.store import IndexStore
from p1.watcher import EventHub, ProjectWatcher


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for watcher condition")


def test_watcher_handles_create_modify_exclude_and_delete(tmp_path: Path) -> None:
    seed = Path(__file__).resolve().parents[1] / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)

    store = IndexStore(chroma_dir=chroma)
    store.sync_workspace(workspace)
    assert store.count() == 38

    hub = EventHub()
    watcher = ProjectWatcher(
        target_root=workspace,
        store=store,
        event_hub=hub,
        use_polling=True,
        poll_interval=0.1,
        debounce_seconds=0.05,
        reconcile_interval=0.15,
    )
    watcher.start()
    try:
        # 1. Create a new file -> incremental index adds its 1 chunk (38 -> 39).
        extra = workspace / "notes" / "extra.py"
        extra.write_text("def ping() -> str:\n    return 'pong'\n", encoding="utf-8")
        _wait_until(lambda: store.count() == 39)
        assert any(
            ev["action"] == "created" and ev["file_path"] == "notes/extra.py"
            for ev in hub.recent()
        )

        # 2. Modify an existing file -> adds 1 new function chunk (39 -> 40).
        extra.write_text(
            "def ping() -> str:\n    return 'pong'\n\n"
            "def pong() -> str:\n    return 'ping'\n",
            encoding="utf-8",
        )
        _wait_until(lambda: store.count() == 40)

        # 3. Temp *.ioc.tmp and .git writes must NEVER be indexed or emit events.
        events_before = len(hub.recent(100))
        (workspace / "notes" / "extra.py.ioc.tmp").write_text("bad\n", encoding="utf-8")
        git_dir = workspace / ".git"
        git_dir.mkdir()
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        time.sleep(0.35)
        assert store.count() == 40
        assert len(hub.recent(100)) == events_before

        # 4. Delete the created file -> removes only its 2 chunks (40 -> 38).
        extra.unlink()
        _wait_until(lambda: store.count() == 38)
        assert store.get_file_chunks("notes/extra.py") == []
        assert any(
            ev["action"] == "deleted" and ev["file_path"] == "notes/extra.py"
            for ev in hub.recent()
        )

        # 5. Pause context suppresses background indexing while Part 3 runs trials.
        with watcher.paused():
            temp_trial = workspace / "notes" / "trial.py"
            temp_trial.write_text("def x():\n    return 1\n", encoding="utf-8")
            time.sleep(0.35)
            assert store.count() == 38
            temp_trial.unlink()
    finally:
        watcher.stop()
