"""Integration tests for Part 1 CLI (p1.index) and FastAPI dashboard API (p1.api)."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from p1.api import create_p1_app
from p1.index import main as cli_main


def test_p1_cli_one_shot_sync(tmp_path: Path, capsys) -> None:
    seed = Path(__file__).resolve().parents[1] / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)

    exit_code = cli_main([str(workspace), "--chroma-dir", str(chroma)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Indexed 8 file(s) -> 38 total chunk(s)" in captured.out


def test_p1_api_endpoints_and_security(tmp_path: Path) -> None:
    seed = Path(__file__).resolve().parents[1] / "demo_seed"
    workspace = tmp_path / "workspace"
    chroma = tmp_path / "chroma"
    shutil.copytree(seed, workspace)

    app = create_p1_app(
        stage="p1",
        target_dir=workspace,
        chroma_dir=chroma,
        watch=False,
    )
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Inception-of-Context" in root_resp.text

        status = client.get("/status").json()
        assert status["status"] == "ok"
        assert status["stage"] == "p1"
        assert status["chunks_indexed"] == 38
        assert status["files_indexed"] == 8

        files_payload = client.get("/files").json()
        assert files_payload["total_files"] == 8
        assert files_payload["total_chunks"] == 38

        service_file = client.get("/file", params={"path": "notes/service.py"}).json()
        assert service_file["path"] == "notes/service.py"
        assert len(service_file["chunks"]) == 8
        assert service_file["chunks"][1]["qualname"] == "NoteService"

        # Path traversal & excluded files must be blocked cleanly.
        assert client.get("/file", params={"path": "../../etc/passwd"}).status_code == 400
        assert client.get("/file", params={"path": "missing.py"}).status_code == 404

        page = client.get("/chunks", params={"offset": 0, "limit": 5, "file": "notes/service.py"}).json()
        assert page["total"] == 8
        assert len(page["items"]) == 5

        # Out-of-range page sizes are clamped to the page size, not rejected with a 422.
        clamped = client.get("/chunks", params={"limit": 2000})
        assert clamped.status_code == 200
        body = clamped.json()
        # 38 chunks exist total, so the clamp yields everything available.
        assert len(body["items"]) == 38
        assert body["total"] == 38
        assert body["limit"] == 200

        # A large but valid page is still clamped to the page size, not a 422.
        huge = client.get("/chunks", params={"limit": 5000}).json()
        assert huge["limit"] == 200
        assert len(huge["items"]) == 38

        exact_limit = client.get("/chunks", params={"limit": 200}).json()
        assert len(exact_limit["items"]) == 38

        # Boundary values still behave.
        zero_page = client.get("/chunks", params={"offset": 0, "limit": 3}).json()
        assert len(zero_page["items"]) == 3
