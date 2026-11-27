# Notes Demo App

A compact Python notes manager used as the target project for Inception-of-Context.

## Architecture

- `main.py`: CLI entry point plus `greet` and `farewell` helper functions.
- `notes/storage.py`: `Note` dataclass and in-memory `Storage` repository.
- `notes/service.py`: `NoteService` enforcing title validation, tag lookup, and search.
- `notes/cli.py`: Argument parsing and command dispatch helpers.

## Validation

Configured in `ioc.config.yml` to compile modified Python files and run the `unittest` suite under `tests/`.
