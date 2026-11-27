"""Entry point for the notes demo application."""

from __future__ import annotations

import sys

from notes.cli import dispatch, parse_args
from notes.service import NoteService


def greet(name: str) -> str:
    """Return a friendly greeting for the given name."""
    return f"Hello, {name}!"


def farewell(name: str) -> str:
    """Return a polite farewell message for the given name."""
    return f"Goodbye, {name}!"


def main(argv: list[str] | None = None) -> int:
    """Run the notes demo CLI or print default sample greetings."""
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print(greet("world"))
        print(farewell("world"))
        return 0
    service = NoteService()
    args = parse_args(argv)
    return dispatch(service, args)


if __name__ == "__main__":
    sys.exit(main())
