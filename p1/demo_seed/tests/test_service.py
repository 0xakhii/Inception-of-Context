"""Unit tests for the notes demo application."""

from __future__ import annotations

import unittest

from main import farewell, greet
from notes.service import NoteService


class TestNoteService(unittest.TestCase):
    """Verify NoteService CRUD, search, tag lookup, and helpers."""

    def setUp(self) -> None:
        self.service = NoteService()

    def test_create_and_find(self) -> None:
        note = self.service.create("Grocery List", body="Milk and coffee", tags=["Home"])
        found = self.service.find(note.id)
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.title, "Grocery List")
        self.assertEqual(found.tags, ["home"])

    def test_create_rejects_blank_title(self) -> None:
        with self.assertRaises(ValueError):
            self.service.create("   ")

    def test_search_and_by_tag(self) -> None:
        self.service.create("Python AST", body="Walk syntax trees", tags=["dev", "ai"])
        self.service.create("Docker Tip", body="Mount outside workspace", tags=["ops"])
        self.assertEqual(len(self.service.search("syntax")), 1)
        self.assertEqual(len(self.service.by_tag("DEV")), 1)

    def test_remove(self) -> None:
        note = self.service.create("Temporary", body="Delete me")
        self.assertTrue(self.service.remove(note.id))
        self.assertFalse(self.service.remove(note.id))
        self.assertIsNone(self.service.find(note.id))

    def test_greetings(self) -> None:
        self.assertEqual(greet("IoC"), "Hello, IoC!")
        self.assertEqual(farewell("IoC"), "Goodbye, IoC!")


if __name__ == "__main__":
    unittest.main()
