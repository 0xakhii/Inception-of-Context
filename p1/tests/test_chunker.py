"""Unit tests for p1.chunker logical AST, config, Markdown, and fallback chunking."""

from __future__ import annotations

from pathlib import Path

from p1.chunker import chunk_file, chunk_text


def test_service_py_matches_logical_class_and_method_boundaries() -> None:
    service_path = (
        Path(__file__).resolve().parents[1] / "demo_seed" / "notes" / "service.py"
    )
    chunks = chunk_file(service_path, "notes/service.py")

    assert [(c.symbol_type, c.qualname, c.parent_class) for c in chunks] == [
        ("module", "<module>", ""),
        ("class", "NoteService", ""),
        ("method", "NoteService.__init__", "NoteService"),
        ("method", "NoteService.create", "NoteService"),
        ("method", "NoteService.find", "NoteService"),
        ("method", "NoteService.search", "NoteService"),
        ("method", "NoteService.by_tag", "NoteService"),
        ("method", "NoteService.remove", "NoteService"),
    ]
    assert chunks[1].start_line == 8
    assert chunks[2].start_line == 11
    assert "def search(" in chunks[5].content


def test_decorators_and_async_functions_include_decorator_lines() -> None:
    storage_path = (
        Path(__file__).resolve().parents[1] / "demo_seed" / "notes" / "storage.py"
    )
    storage_chunks = chunk_file(storage_path, "notes/storage.py")
    note_cls = next(c for c in storage_chunks if c.qualname == "Note")
    assert note_cls.start_line == 8
    assert note_cls.content.startswith("@dataclass\nclass Note:")

    source = (
        '@app.get("/health")\n'
        "@require_local\n"
        "async def healthz() -> dict[str, str]:\n"
        '    return {"status": "ok"}\n'
    )
    chunks = chunk_text(source, "server.py")
    assert len(chunks) == 1
    assert chunks[0].symbol_type == "function"
    assert chunks[0].qualname == "healthz"
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 4
    assert chunks[0].signature.startswith("async def healthz")


def test_broken_python_falls_back_to_regex_gracefully() -> None:
    broken = (
        "def first(x):\n"
        "    return x + 1\n\n"
        "@dec\n"
        "def incomplete(:\n"
        "    pass\n"
    )
    chunks = chunk_text(broken, "broken.py")
    assert [c.qualname for c in chunks] == ["first", "incomplete"]
    assert chunks[1].content.startswith("@dec\ndef incomplete")


def test_markdown_ignores_hashes_inside_fenced_code_blocks() -> None:
    md = (
        "# Title\n"
        "Intro text.\n\n"
        "```bash\n"
        "# This is a shell comment, not a heading\n"
        "echo ok\n"
        "```\n\n"
        "## Usage\n"
        "Run make up.\n"
    )
    chunks = chunk_text(md, "GUIDE.md")
    assert [c.symbol_name for c in chunks] == ["Title", "Usage"]
    assert "# This is a shell comment" in chunks[0].content


def test_config_chunking_collision_ids_and_line_shift_hash_stability() -> None:
    ioc_cfg = Path(__file__).resolve().parents[1] / "demo_seed" / "ioc.config.yml"
    cfg_chunks = chunk_file(ioc_cfg, "ioc.config.yml")
    assert len(cfg_chunks) == 1
    assert cfg_chunks[0].symbol_type == "config"

    compose_yml = (
        "services:\n"
        "  ollama:\n"
        "    image: ollama/ollama\n"
        "volumes:\n"
        "  ollama_data:\n"
    )
    yaml_chunks = chunk_text(compose_yml, "docker-compose.yml")
    assert [c.symbol_name for c in yaml_chunks] == ["services", "volumes"]

    prop_src = (
        "class Item:\n"
        "    @property\n"
        "    def value(self) -> int:\n"
        "        return 1\n\n"
        "    @value.setter\n"
        "    def value(self, v: int) -> None:\n"
        "        self._v = v\n"
    )
    prop_chunks = chunk_text(prop_src, "item.py")
    ids = [c.chunk_id for c in prop_chunks]
    assert len(ids) == len(set(ids))
    assert "item.py::method::Item.value" in ids
    assert "item.py::method::Item.value#2" in ids

    fn_base = "def hello():\n    return 'hi'\n"
    fn_shifted = "\n\n# comment\n\n" + fn_base
    c1 = next(c for c in chunk_text(fn_base, "mod.py") if c.qualname == "hello")
    c2 = next(c for c in chunk_text(fn_shifted, "mod.py") if c.qualname == "hello")
    assert c1.start_line == 1 and c2.start_line == 5
    assert c1.content_hash == c2.content_hash
