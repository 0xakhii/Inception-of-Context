"""High-level note operations layered on top of Storage."""

from __future__ import annotations

from .storage import Note, Storage


class NoteService:
    """Business logic facade validating inputs and querying stored notes."""

    def __init__(self, storage: Storage | None = None) -> None:
        self.storage = storage or Storage()

    def create(
        self,
        title: str,
        body: str = "",
        tags: list[str] | None = None,
    ) -> Note:
        """Create a note after stripping whitespace and normalizing tags."""
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("title must not be empty")
        clean_tags = [tag.strip().lower() for tag in (tags or []) if tag.strip()]
        return self.storage.add(title=clean_title, body=body, tags=clean_tags)

    def find(self, note_id: int) -> Note | None:
        """Look up a single note by its integer identifier."""
        return self.storage.get(note_id)

    def search(self, term: str) -> list[Note]:
        """Return notes whose title or body contains term (case-insensitive)."""
        needle = (term or "").strip().lower()
        if not needle:
            return []
        return [
            note
            for note in self.storage.list_all()
            if needle in note.title.lower() or needle in note.body.lower()
        ]

    def by_tag(self, tag: str) -> list[Note]:
        """Return all notes carrying the given normalized tag."""
        clean_tag = (tag or "").strip().lower()
        if not clean_tag:
            return []
        return [note for note in self.storage.list_all() if clean_tag in note.tags]

    def remove(self, note_id: int) -> bool:
        """Remove a note by ID, returning True when deleted."""
        return self.storage.delete(note_id)
