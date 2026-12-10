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

def quote(name: str) -> str:
    """Return a motivational quote for the given name."""
    return f"Keep going, {name}! You're doing great!"


def additional_message(name: str) -> str:
    """Return an additional message for the given name."""
    return f"Remember to take breaks, {name}!"


def main(argv: list[str] | None = None) -> int:
    """Run the notes demo CLI or print default sample greetings."""
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print(greet(argv[0] if argv else "User"))
        print(farewell(argv[0] if argv else "User"))
        print(quote(argv[0] if argv else "User"))
        print(additional_message(argv[0] if argv else "User"))
        return 0
    service = NoteService()
    args = parse_args(argv)
    return dispatch(service, args)


if __name__ == "__main__":
    sys.exit(main())
