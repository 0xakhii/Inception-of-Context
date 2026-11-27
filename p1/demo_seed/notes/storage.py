"""In-memory note model and storage repository."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Note:
    """Represents a single user note with optional body text and tags."""

    id: int
    title: str
    body: str = ""
    tags: list[str] = field(default_factory=list)


class Storage:
    """Minimal in-memory repository storing Note objects by integer ID."""

    def __init__(self) -> None:
        self._items: dict[int, Note] = {}
        self._next_id: int = 1

    def add(self, title: str, body: str = "", tags: list[str] | None = None) -> Note:
        """Create and persist a new note with an auto-incremented ID."""
        note = Note(
            id=self._next_id,
            title=title,
            body=body,
            tags=list(tags or []),
        )
        self._items[note.id] = note
        self._next_id += 1
        return note

    def get(self, note_id: int) -> Note | None:
        """Return a note by ID, or None if missing."""
        return self._items.get(note_id)

    def list_all(self) -> list[Note]:
        """Return all stored notes sorted by insertion ID."""
        return [self._items[key] for key in sorted(self._items)]

    def delete(self, note_id: int) -> bool:
        """Delete a note by ID, returning True if it existed."""
        return self._items.pop(note_id, None) is not None
