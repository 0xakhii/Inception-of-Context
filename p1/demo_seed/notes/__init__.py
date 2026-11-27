"""Notes demo package exporting storage and service primitives."""

from .service import NoteService
from .storage import Note, Storage

__all__ = ["Note", "Storage", "NoteService"]
