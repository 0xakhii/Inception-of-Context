"""Command-line argument parsing and dispatch helpers."""

from __future__ import annotations

import argparse

from .service import NoteService


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the notes demo command."""
    parser = argparse.ArgumentParser(description="Notes demo CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    add_cmd = sub.add_parser("add", help="Create a new note")
    add_cmd.add_argument("title", help="Note title")
    add_cmd.add_argument("--body", default="", help="Optional body text")
    add_cmd.add_argument("--tag", action="append", default=[], help="Optional tag")

    search_cmd = sub.add_parser("search", help="Search notes by keyword")
    search_cmd.add_argument("term", help="Search term")

    sub.add_parser("list", help="List all notes")
    return parser.parse_args(argv)


def dispatch(service: NoteService, args: argparse.Namespace) -> int:
    """Execute a parsed CLI subcommand against NoteService."""
    if args.command == "add":
        note = service.create(title=args.title, body=args.body, tags=args.tag)
        print(f"Created #{note.id}: {note.title}")
        return 0
    if args.command == "search":
        matches = service.search(args.term)
        for note in matches:
            print(f"[{note.id}] {note.title}")
        return 0
    if args.command == "list":
        for note in service.storage.list_all():
            print(f"[{note.id}] {note.title}")
        return 0
    return 1
