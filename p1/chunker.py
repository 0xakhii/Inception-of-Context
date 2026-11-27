"""Logical AST, configuration, Markdown, and regex fallback chunker for Part 1."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_YAML_TOP_KEY_RE = re.compile(r"^([A-Za-z0-9_.-]+)\s*:(?:\s*(.*))?$")
_TOML_SECTION_RE = re.compile(r"^\s*\[+([^\[\]]+)\]+\s*(?:#.*)?$")
_REGEX_DEF_RE = re.compile(
    r"^[ \t]*(?:export\s+(?:default\s+)?)?"
    r"(async\s+def|def|class|async\s+function|function|func|fn)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
_DECORATOR_RE = re.compile(r"^[ \t]*@")

_MARKDOWN_EXTS = frozenset({".md", ".markdown"})
_YAML_EXTS = frozenset({".yml", ".yaml"})
_TOML_INI_EXTS = frozenset({".toml", ".ini", ".cfg"})
_CODE_FALLBACK_EXTS = frozenset(
    {".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".java", ".sh"}
)


@dataclass(frozen=True)
class CodeChunk:
    """A logical code, documentation, or configuration chunk extracted from disk."""

    chunk_id: str
    file_path: str
    symbol_name: str
    qualname: str
    symbol_type: str
    parent_class: str
    signature: str
    start_line: int
    end_line: int
    content: str
    content_hash: str

    def to_document(self) -> str:
        """Render contextualized text used for embeddings and BM25 lexical search."""
        header = f"File: {self.file_path} | {self.symbol_type}: {self.qualname}"
        return f"{header}\n{self.content}"


@dataclass(frozen=True)
class _RawSpan:
    symbol_name: str
    qualname: str
    symbol_type: str
    parent_class: str
    start_line: int
    end_line: int


def _trim_blank_span(lines: list[str], start: int, end: int) -> tuple[int, int] | None:
    """Shrink 1-indexed inclusive [start, end] to exclude leading/trailing blank lines."""
    s = max(1, start)
    e = min(len(lines), end)
    while s <= e and not lines[s - 1].strip():
        s += 1
    while e >= s and not lines[e - 1].strip():
        e -= 1
    return (s, e) if s <= e else None


def _node_start_line(node: ast.AST) -> int:
    """Return earliest line number of node including any decorators."""
    decorators = getattr(node, "decorator_list", ())
    lines = [getattr(node, "lineno", 1), *(getattr(d, "lineno", 1) for d in decorators)]
    return min(lines)


def _node_end_line(node: ast.AST) -> int:
    return int(getattr(node, "end_lineno", getattr(node, "lineno", 1)))


def _first_signature_line(lines: list[str], start: int, end: int) -> str:
    for line_no in range(start, end + 1):
        stripped = lines[line_no - 1].strip()
        if stripped and not stripped.startswith("@"):
            return stripped[:160]
    return lines[start - 1].strip()[:160]


def _build_chunks(rel_path: str, lines: list[str], spans: list[_RawSpan]) -> list[CodeChunk]:
    """Convert raw line spans into deterministic CodeChunk objects with unique IDs."""
    chunks: list[CodeChunk] = []
    seen_ids: dict[str, int] = {}

    for span in sorted(spans, key=lambda item: (item.start_line, item.end_line)):
        trimmed = _trim_blank_span(lines, span.start_line, span.end_line)
        if trimmed is None:
            continue
        start_line, end_line = trimmed
        content = "\n".join(lines[start_line - 1 : end_line])
        if not content.strip():
            continue

        base_id = f"{rel_path}::{span.symbol_type}::{span.qualname}"
        count = seen_ids.get(base_id, 0) + 1
        seen_ids[base_id] = count
        chunk_id = base_id if count == 1 else f"{base_id}#{count}"

        # Hash chunk_id + content without line offsets so line shifts above don't re-embed.
        digest = hashlib.sha256(f"{chunk_id}\0{content}".encode("utf-8")).hexdigest()
        chunks.append(
            CodeChunk(
                chunk_id=chunk_id,
                file_path=rel_path,
                symbol_name=span.symbol_name,
                qualname=span.qualname,
                symbol_type=span.symbol_type,
                parent_class=span.parent_class,
                signature=_first_signature_line(lines, start_line, end_line),
                start_line=start_line,
                end_line=end_line,
                content=content,
                content_hash=digest,
            )
        )
    return chunks


def _collect_class_spans(
    cls_node: ast.ClassDef,
    lines: list[str],
    parent_qualname: str = "",
    parent_class: str = "",
) -> list[_RawSpan]:
    """Split a ClassDef into a class header chunk and individual nested method chunks."""
    cls_start = _node_start_line(cls_node)
    cls_end = _node_end_line(cls_node)
    qual = f"{parent_qualname}.{cls_node.name}" if parent_qualname else cls_node.name

    children = [
        child
        for child in cls_node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not children:
        return [
            _RawSpan(
                symbol_name=cls_node.name,
                qualname=qual,
                symbol_type="class",
                parent_class=parent_class,
                start_line=cls_start,
                end_line=cls_end,
            )
        ]

    spans: list[_RawSpan] = []
    first_child_start = _node_start_line(children[0])
    header_span = _trim_blank_span(lines, cls_start, first_child_start - 1)
    if header_span is not None:
        spans.append(
            _RawSpan(
                symbol_name=cls_node.name,
                qualname=qual,
                symbol_type="class",
                parent_class=parent_class,
                start_line=header_span[0],
                end_line=header_span[1],
            )
        )

    cursor = first_child_start
    for child in children:
        c_start = _node_start_line(child)
        c_end = _node_end_line(child)
        gap = _trim_blank_span(lines, cursor, c_start - 1)
        if gap is not None:
            spans.append(
                _RawSpan(
                    symbol_name=f"{cls_node.name}.<body>",
                    qualname=f"{qual}.<body>",
                    symbol_type="class",
                    parent_class=parent_class,
                    start_line=gap[0],
                    end_line=gap[1],
                )
            )
        if isinstance(child, ast.ClassDef):
            spans.extend(
                _collect_class_spans(
                    child,
                    lines,
                    parent_qualname=qual,
                    parent_class=cls_node.name,
                )
            )
        else:
            spans.append(
                _RawSpan(
                    symbol_name=child.name,
                    qualname=f"{qual}.{child.name}",
                    symbol_type="method",
                    parent_class=qual,
                    start_line=c_start,
                    end_line=c_end,
                )
            )
        cursor = c_end + 1

    tail = _trim_blank_span(lines, cursor, cls_end)
    if tail is not None:
        spans.append(
            _RawSpan(
                symbol_name=f"{cls_node.name}.<body>",
                qualname=f"{qual}.<body>",
                symbol_type="class",
                parent_class=parent_class,
                start_line=tail[0],
                end_line=tail[1],
            )
        )
    return spans


def _chunk_python_ast(text: str, rel_path: str) -> list[CodeChunk]:
    """Parse Python source via ast.parse into module, class, method, and function chunks."""
    tree = ast.parse(text)
    lines = text.splitlines()
    if not lines:
        return []

    spans: list[_RawSpan] = []
    cursor = 1

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = _node_start_line(node)
            end = _node_end_line(node)
            gap = _trim_blank_span(lines, cursor, start - 1)
            if gap is not None:
                spans.append(
                    _RawSpan(
                        symbol_name="<module>",
                        qualname="<module>",
                        symbol_type="module",
                        parent_class="",
                        start_line=gap[0],
                        end_line=gap[1],
                    )
                )
            if isinstance(node, ast.ClassDef):
                spans.extend(_collect_class_spans(node, lines))
            else:
                spans.append(
                    _RawSpan(
                        symbol_name=node.name,
                        qualname=node.name,
                        symbol_type="function",
                        parent_class="",
                        start_line=start,
                        end_line=end,
                    )
                )
            cursor = end + 1

    tail = _trim_blank_span(lines, cursor, len(lines))
    if tail is not None:
        spans.append(
            _RawSpan(
                symbol_name="<module>",
                qualname="<module>",
                symbol_type="module",
                parent_class="",
                start_line=tail[0],
                end_line=tail[1],
            )
        )
    return _build_chunks(rel_path, lines, spans)


def _chunk_by_regex(text: str, rel_path: str) -> list[CodeChunk]:
    """Fallback logical block splitter for syntax-broken Python and other code files."""
    lines = text.splitlines()
    if not lines:
        return []

    markers: list[tuple[int, str, str]] = []
    for idx, line in enumerate(lines, start=1):
        match = _REGEX_DEF_RE.match(line)
        if not match:
            continue
        kw, name = match.group(1), match.group(2)
        start = idx
        while start > 1 and _DECORATOR_RE.match(lines[start - 2]):
            start -= 1
        sym_type = "class" if kw == "class" else "function"
        if not markers or start > markers[-1][0]:
            markers.append((start, sym_type, name))

    if not markers:
        return _build_chunks(
            rel_path,
            lines,
            [_RawSpan("<block>", "<block>", "block", "", 1, len(lines))],
        )

    spans: list[_RawSpan] = []
    if markers[0][0] > 1:
        spans.append(_RawSpan("<module>", "<module>", "module", "", 1, markers[0][0] - 1))

    for i, (start, sym_type, name) in enumerate(markers):
        end = markers[i + 1][0] - 1 if i + 1 < len(markers) else len(lines)
        spans.append(_RawSpan(name, name, sym_type, "", start, end))
    return _build_chunks(rel_path, lines, spans)


def _chunk_markdown(text: str, rel_path: str) -> list[CodeChunk]:
    """Split Markdown documents on ATX headings while ignoring headings inside code fences."""
    lines = text.splitlines()
    if not lines:
        return []

    headings: list[tuple[int, str]] = []
    active_fence: str | None = None

    for idx, line in enumerate(lines, start=1):
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if active_fence is None:
                active_fence = marker[0]
            elif marker[0] == active_fence:
                active_fence = None
            continue
        if active_fence is not None:
            continue

        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            headings.append((idx, heading_match.group(2).strip()))

    if not headings:
        return _build_chunks(
            rel_path,
            lines,
            [_RawSpan("<document>", "<document>", "section", "", 1, len(lines))],
        )

    spans: list[_RawSpan] = []
    if headings[0][0] > 1:
        spans.append(_RawSpan("<intro>", "<intro>", "section", "", 1, headings[0][0] - 1))
    for i, (start, title) in enumerate(headings):
        end = headings[i + 1][0] - 1 if i + 1 < len(headings) else len(lines)
        spans.append(_RawSpan(title, title, "section", "", start, end))
    return _build_chunks(rel_path, lines, spans)


def _chunk_yaml(text: str, rel_path: str) -> list[CodeChunk]:
    """Split multi-section YAML on top-level blocks; keep flat YAML configs as 1 chunk."""
    lines = text.splitlines()
    if not lines:
        return []

    top_keys: list[tuple[int, str, bool]] = []
    for idx, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _YAML_TOP_KEY_RE.match(line)
        if match:
            has_inline_value = bool(match.group(2) and not match.group(2).startswith("#"))
            top_keys.append((idx, match.group(1), has_inline_value))

    if len(top_keys) <= 1:
        name = top_keys[0][1] if top_keys else "<config>"
        return _build_chunks(
            rel_path, lines, [_RawSpan(name, name, "config", "", 1, len(lines))]
        )

    # Check if any top-level key contains nested indented lines (like docker-compose.yml).
    has_nested_section = False
    for i, (start, _, inline_val) in enumerate(top_keys):
        end = top_keys[i + 1][0] - 1 if i + 1 < len(top_keys) else len(lines)
        if not inline_val and any(lines[ln - 1].startswith((" ", "\t", "-")) for ln in range(start + 1, end + 1)):
            has_nested_section = True
            break

    if not has_nested_section:
        return _build_chunks(
            rel_path, lines, [_RawSpan("<config>", "<config>", "config", "", 1, len(lines))]
        )

    spans: list[_RawSpan] = []
    if top_keys[0][0] > 1:
        spans.append(_RawSpan("<header>", "<header>", "config", "", 1, top_keys[0][0] - 1))
    for i, (start, key, _) in enumerate(top_keys):
        end = top_keys[i + 1][0] - 1 if i + 1 < len(top_keys) else len(lines)
        spans.append(_RawSpan(key, key, "config", "", start, end))
    return _build_chunks(rel_path, lines, spans)


def _chunk_toml_or_ini(text: str, rel_path: str) -> list[CodeChunk]:
    """Split TOML or INI configuration files by [section] headers."""
    lines = text.splitlines()
    if not lines:
        return []

    sections: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        match = _TOML_SECTION_RE.match(line)
        if match:
            sections.append((idx, match.group(1).strip()))

    if not sections:
        return _build_chunks(
            rel_path, lines, [_RawSpan("<config>", "<config>", "config", "", 1, len(lines))]
        )

    spans: list[_RawSpan] = []
    if sections[0][0] > 1:
        spans.append(_RawSpan("<root>", "<root>", "config", "", 1, sections[0][0] - 1))
    for i, (start, name) in enumerate(sections):
        end = sections[i + 1][0] - 1 if i + 1 < len(sections) else len(lines)
        spans.append(_RawSpan(name, name, "config", "", start, end))
    return _build_chunks(rel_path, lines, spans)


def _chunk_json(text: str, rel_path: str) -> list[CodeChunk]:
    """Keep compact JSON as one config chunk; split large multi-key JSON objects by key."""
    lines = text.splitlines()
    if not lines:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return _build_chunks(
            rel_path, lines, [_RawSpan("<config>", "<config>", "config", "", 1, len(lines))]
        )

    if not isinstance(parsed, dict) or len(lines) <= 25:
        return _build_chunks(
            rel_path, lines, [_RawSpan("<config>", "<config>", "config", "", 1, len(lines))]
        )

    key_pattern = re.compile(r'^\s{1,4}"([^"]+)"\s*:')
    keys: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        match = key_pattern.match(line)
        if match and match.group(1) in parsed:
            keys.append((idx, match.group(1)))

    if len(keys) <= 1:
        return _build_chunks(
            rel_path, lines, [_RawSpan("<config>", "<config>", "config", "", 1, len(lines))]
        )

    spans = [
        _RawSpan(
            key,
            key,
            "config",
            "",
            start,
            keys[i + 1][0] - 1 if i + 1 < len(keys) else len(lines),
        )
        for i, (start, key) in enumerate(keys)
    ]
    return _build_chunks(rel_path, lines, spans)


def chunk_text(text: str, rel_path: str) -> list[CodeChunk]:
    """Chunk source, configuration, or documentation text into logical CodeChunks."""
    if not text.strip():
        return []

    ext = Path(rel_path).suffix.lower()
    if ext == ".py":
        try:
            return _chunk_python_ast(text, rel_path)
        except SyntaxError:
            return _chunk_by_regex(text, rel_path)
    if ext in _MARKDOWN_EXTS:
        return _chunk_markdown(text, rel_path)
    if ext in _YAML_EXTS:
        return _chunk_yaml(text, rel_path)
    if ext in _TOML_INI_EXTS:
        return _chunk_toml_or_ini(text, rel_path)
    if ext == ".json":
        return _chunk_json(text, rel_path)
    if ext in _CODE_FALLBACK_EXTS:
        return _chunk_by_regex(text, rel_path)

    lines = text.splitlines()
    return _build_chunks(
        rel_path, lines, [_RawSpan("<block>", "<block>", "block", "", 1, len(lines))]
    )


def chunk_file(abs_path: Path, rel_path: str) -> list[CodeChunk]:
    """Read a UTF-8 file from disk and split it into logical CodeChunks."""
    text = abs_path.read_text(encoding="utf-8")
    return chunk_text(text, rel_path)
