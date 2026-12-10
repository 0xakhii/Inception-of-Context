"""Auto Git commit with LLM-generated messages for the Bonus layer.

``GitAutoCommitter`` makes sure the target workspace is a git repository (with a
``.gitignore`` that keeps ``*.ioc.tmp`` and ``.ioc_snapshots/`` out of Git),
asks the local LLM for a Conventional Commit message, and commits the touched
paths.  Every failure degrades to a ``GitCommitResult(committed=False, ...)``:
this module never raises out of :meth:`GitAutoCommitter.commit_patch` and never
touches the network (the LLM is the caller's existing local client).
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# Paths that must never be staged, committed, or committed-by-accident.
_IGNORE_PATHS = ("*.ioc.tmp", ".ioc_snapshots/")

_COMMIT_MODEL_FALLBACK = "ioc-commit"
_TEMPERATURE = 0.0
_NUM_CTX = 2048
_GIT_TIMEOUT_SECONDS = 60

_MESSAGE_PARAM_NAMES = frozenset({"messages", "prompt", "input", "msgs"})
_SYSTEM_PROMPT = """You are a senior engineer writing Git commit messages.

Given a short description of a code change and the files it touches, return one
Conventional Commit message in exactly this shape:

<type>[(scope)]: imperative summary

<optional blank line>
<optional 1-3 line body explaining why>

Rules:
- type is one of: feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert.
- The subject line MUST be 72 characters or fewer, imperative mood, and must not
  end with a period.
- Do not wrap the subject across lines and do not add a "Commit message:" prefix.
- Do not use code fences, quotes, or bullet lists around the message.
- Only add a body when it adds real information; otherwise return the subject alone.
- Return only the message text, nothing else."""

_USER_PROMPT = """Change summary: {summary}
{extra}Files touched:
{files}

Write the commit message now."""


def _fallback_result(
    committed: bool = False,
    hash: str = "",
    message: str = "",
    files: Optional[list[str]] = None,
    error: str = "",
) -> Any:
    """Last-resort result when ``bonus.schemas`` is missing or unbuildable."""
    payload: dict[str, Any] = {
        "committed": committed,
        "commit_hash": hash,
        "short_hash": hash[:7] if hash else "",
        "message": message,
        "files_changed": list(files or []),
        "additions": 0,
        "deletions": 0,
        "error": error or None,
    }
    fields = getattr(GitCommitResult, "model_fields", None)
    if fields is not None:
        if "hash" in fields and "commit_hash" not in fields:
            payload["hash"] = hash
        if "files" in fields and "files_changed" not in fields:
            payload["files"] = list(files or [])
    if not isinstance(GitCommitResult, type):
        return payload
    try:
        return GitCommitResult(**payload)
    except Exception:
        construct = getattr(GitCommitResult, "model_construct", None)
        if callable(construct):
            try:
                return construct(**payload)
            except Exception:
                pass
        return payload


def _load_git_commit_result() -> tuple[Any, bool]:
    """Import ``GitCommitResult`` from ``bonus.schemas`` (or the fallback dataclass)."""
    for module_name in ("bonus.schemas", "schemas"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        candidate = getattr(module, "GitCommitResult", None)
        if candidate is not None:
            return candidate, True
    try:  # pragma: no cover - depends on how the module is imported
        from .schemas import GitCommitResult  # type: ignore

        return GitCommitResult, True
    except ImportError:
        pass

    @dataclass
    class _FallbackGitCommitResult:
        committed: bool = False
        hash: str = ""
        message: str = ""
        files: list[str] = field(default_factory=list)
        error: str = ""

    return _FallbackGitCommitResult, False


GitCommitResult, _SCHEMA_IMPORT_OK = _load_git_commit_result()

__all__ = ["GitAutoCommitter", "GitCommitResult"]


def _GIT_RUN(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run an external command in ``cwd``; return a status-127 result instead of raising."""
    try:
        return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True, timeout=_GIT_TIMEOUT_SECONDS)
    except FileNotFoundError:
        return subprocess.CompletedProcess(args, 127, "", "git executable not found")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "", f"command timed out after {_GIT_TIMEOUT_SECONDS}s")
    except OSError as exc:  # pragma: no cover - permission/format errors
        return subprocess.CompletedProcess(args, 126, "", f"could not execute command: {exc}")


def _touched_paths(root: Path) -> list[str]:
    """Return the paths changed by the just-created commit (tracked additions, edits, deletes)."""
    proc = _GIT_RUN(["git", "show", "--name-status", "--format=", "HEAD"], root)
    paths: list[str] = []
    for line in (proc.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0].strip()
        if status.startswith("R") or status.startswith("C"):
            if len(parts) >= 3:
                paths.append(parts[2].strip())
        else:
            path = parts[-1].strip()
            if path:
                paths.append(path)
    return paths


def _error_text(proc: subprocess.CompletedProcess[str]) -> str:
    """Best human-readable git error from a completed process."""
    stderr = (proc.stderr or "").strip()
    stdout = (proc.stdout or "").strip()
    if stderr:
        return stderr
    if stdout:
        return stdout
    return f"git exited with status {proc.returncode}"


class GitAutoCommitter:

    def __init__(
        self,
        target_root: Path,
        llm: Any = None,
        git_binary: str = "git",
        enabled: bool = True,
    ) -> None:
        self.target_root = Path(target_root).resolve()
        self.llm = llm
        self.git_binary = git_binary
        self.enabled = enabled
        # Override this (or set it on the llm object) to pick a specific chat model.
        self.model = self._resolve_model(llm)
        # Human-readable reason when ensure_repo() could not prepare the repo.
        self.last_error: str = ""
        # Whether __init__/ensure_repo created a brand-new .git directory.
        self.created_repository = False

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _resolve_model(llm: Any) -> str:
        """Prefer a model name carried by the LLM object, else a sane default."""
        for attribute in ("code_model", "model", "model_name"):
            value = getattr(llm, attribute, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return _COMMIT_MODEL_FALLBACK

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run git in the target root; never raises (missing binary/timeouts return status 127/124)."""
        command = [self.git_binary, *args]
        if not self.target_root.is_dir():
            return subprocess.CompletedProcess(
                command,
                127,
                "",
                f"target workspace does not exist: {self.target_root}",
            )
        try:
            return subprocess.run(
                command,
                cwd=str(self.target_root),
                capture_output=True,
                text=True,
                timeout=_GIT_TIMEOUT_SECONDS,
            )
        except FileNotFoundError:
            return subprocess.CompletedProcess(
                command,
                127,
                "",
                f"git executable not found: {self.git_binary!r}",
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(
                command,
                124,
                "",
                f"git command timed out after {_GIT_TIMEOUT_SECONDS}s: {' '.join(args)}",
            )
        except OSError as exc:  # pragma: no cover - permission/format errors
            return subprocess.CompletedProcess(command, 126, "", f"could not execute git: {exc}")

    def _result(
        self,
        *,
        committed: bool,
        hash: str = "",
        message: str = "",
        files: Optional[list[str]] = None,
        error: str = "",
        additions: int = 0,
        deletions: int = 0,
        created_repository: Optional[bool] = None,
    ) -> Any:
        """Build a ``GitCommitResult`` that matches the Bonus schema's real fields.

        ``bonus.schemas.GitCommitResult`` declares ``commit_hash``/``short_hash``/
        ``files_changed``; the internal helper historically used ``hash``/``files``.
        We map to the schema's names explicitly so a returned result serialises with
        a populated hash and file list instead of empty defaults, and we fall back to
        the ``hash``/``files`` names for any alternate/older schema definition.
        """
        short = hash[:7] if hash else ""
        payload: dict[str, Any] = {
            "committed": committed,
            "commit_hash": hash,
            "short_hash": short,
            "message": message,
            "files_changed": list(files or []),
            "additions": additions,
            "deletions": deletions,
            "error": error or None,
        }
        fields = getattr(GitCommitResult, "model_fields", None)
        if fields is not None:
            if "attempted" in fields:
                payload["attempted"] = committed or bool(error)
            if "created_repository" in fields:
                if created_repository is not None:
                    payload["created_repository"] = bool(created_repository)
                else:
                    payload["created_repository"] = bool(getattr(self, "created_repository", False))
            if "branch" in fields and committed:
                branch_proc = self._git("rev-parse", "--abbrev-ref", "HEAD")
                if branch_proc.returncode == 0:
                    payload["branch"] = (branch_proc.stdout or "").strip()
            # Alternate schema using the original hash/files names.
            if "hash" in fields and "commit_hash" not in fields:
                payload["hash"] = hash
            if "files" in fields and "files_changed" not in fields:
                payload["files"] = list(files or [])
        try:
            return GitCommitResult(**payload)
        except Exception:
            alternate = {
                "committed": committed,
                "commit_hash": hash,
                "message": message,
                "paths": list(files or []),
                "stderr": error,
            }
            try:
                return GitCommitResult(**alternate)
            except Exception:
                construct = getattr(GitCommitResult, "model_construct", None)
                if callable(construct):
                    try:
                        return construct(**payload)
                    except Exception:
                        pass
                return _fallback_result(**payload)

    # ------------------------------------------------------------------ repo setup
    def _is_git_repo(self) -> bool:
        """True when ``target_root`` is already inside a usable work tree."""
        proc = self._git("rev-parse", "--is-inside-work-tree")
        return proc.returncode == 0

    def _ensure_gitignore(self) -> None:
        """Ensure ``*.ioc.tmp`` and ``.ioc_snapshots/`` are ignored by the repository.

        The repository-root ``.gitignore`` (created when missing) is updated, so
        the ignore rule is visible and committed when the repo is first used. The
        same patterns are mirrored into ``.git/info/exclude`` as a second line of
        defence, because a user-owned ``.gitignore`` may later exclude/override
        them without our knowledge.

        The repo-root ``.gitignore`` is a normal workspace file; it shows up in
        ``git status``/the first commit, which is intended.
        """
        try:
            gitignore = self.target_root / ".gitignore"
            existing = ""
            if gitignore.is_file():
                try:
                    existing = gitignore.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    existing = ""

            present = {line.strip() for line in existing.splitlines() if line.strip()}
            missing = [pattern for pattern in _IGNORE_PATHS if pattern not in present]
            if missing:
                addition = "\n".join(missing) + "\n"
                if existing and not existing.endswith("\n"):
                    addition = "\n" + addition
                try:
                    gitignore.write_text(existing + addition, encoding="utf-8")
                except OSError:
                    # Non-fatal: the exclude file below still keeps the paths out.
                    pass

            try:
                git_dir = self._git("rev-parse", "--git-dir")
                if git_dir.returncode == 0:
                    git_dir_path = (git_dir.stdout or "").strip()
                    if git_dir_path:
                        if not Path(git_dir_path).is_absolute():
                            git_dir_path = str((self.target_root / git_dir_path).resolve())
                        exclude = Path(git_dir_path) / "info" / "exclude"
                        exclude.parent.mkdir(parents=True, exist_ok=True)
                        exclude_text = ""
                        if exclude.is_file():
                            try:
                                exclude_text = exclude.read_text(encoding="utf-8", errors="replace")
                            except OSError:
                                exclude_text = ""
                        exclude_present = {
                            line.strip() for line in exclude_text.splitlines() if line.strip()
                        }
                        exclude_missing = [p for p in _IGNORE_PATHS if p not in exclude_present]
                        if exclude_missing:
                            excl_addition = "\n".join(exclude_missing) + "\n"
                            if exclude_text and not exclude_text.endswith("\n"):
                                excl_addition = "\n" + excl_addition
                            exclude.write_text(exclude_text + excl_addition, encoding="utf-8")
            except OSError:
                # Non-fatal: best effort only.
                pass
        except OSError:
            # Non-fatal: if we cannot write ignores, simply do not add them.
            pass

    def ensure_repo(self) -> bool:
        """Create the git repository if needed and keep the required ignore rules.

        Returns ``True`` when the workspace is a usable repository (or was just
        initialized) and ``False`` when git is missing/unavailable or init failed.
        """
        try:
            if not self.target_root.is_dir():
                self.target_root.mkdir(parents=True, exist_ok=True)

            was_inside_repo = self._is_git_repo()
            if not was_inside_repo:
                self.created_repository = True
                init = self._git("init", "--quiet")
                if init.returncode != 0:
                    init = self._git("init")
                if init.returncode != 0:
                    return False
                if self._git("rev-parse", "--is-inside-work-tree").returncode != 0:
                    return False

            self._ensure_gitignore()
            if not was_inside_repo:
                self.created_repository = True
            return True
        except Exception as exc:
            self.last_error = str(exc)
            return False

    def _diagnose_repo(self) -> str:
        """Best-effort explanation of why ensure_repo() may have failed."""
        if not self.target_root.is_dir():
            return f"target workspace does not exist: {self.target_root}"
        proc = self._git("rev-parse", "--is-inside-work-tree")
        if proc.returncode == 0:
            return ""
        detail = _error_text(proc)
        if "not a git repository" in detail.lower():
            return detail
        init = self._git("init")
        if init.returncode == 0:
            return ""
        return _error_text(init)

    # ------------------------------------------------------------------ messaging
    def _build_messages(
        self,
        patch: Any,
        summary_hint: str = "",
    ) -> list[dict[str, str]]:
        summary = (getattr(patch, "summary", "") or "").strip()
        files = getattr(patch, "files", None) or []
        file_lines = "\n".join(
            f"- {getattr(item, 'path', '?')} ({getattr(item, 'op', 'modify')})" for item in files
        ) or "- (none)"

        extra = f"Intent hint: {(summary_hint or '').strip()}\n" if (summary_hint or "").strip() else ""
        user_prompt = _USER_PROMPT.format(
            summary=summary or "(no summary)",
            extra=extra,
            files=file_lines,
        )
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    def _call_chat(self, messages: list[dict[str, str]]) -> str:
        """Call ``llm.chat`` across the model-first and messages-first conventions."""
        chat = getattr(self.llm, "chat", None)
        if not callable(chat):
            raise TypeError("llm.chat is not callable")

        common: dict[str, Any] = {"temperature": _TEMPERATURE, "num_ctx": _NUM_CTX}
        try:
            signature = inspect.signature(chat)
        except (TypeError, ValueError):
            signature = None

        if signature is not None:
            params = signature.parameters
            positional = [
                p
                for p in params.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
            names = set(params)
            accepts_kwargs = any(p.kind is p.VAR_KEYWORD for p in params.values())
            accepts_args = any(p.kind is p.VAR_POSITIONAL for p in params.values())
            filtered = {k: v for k, v in common.items() if accepts_kwargs or k in names}
            first = positional[0].name if positional else ""

            if first in _MESSAGE_PARAM_NAMES:
                # Convention: chat(messages, ...) — the model is a keyword arg.
                kwargs = dict(filtered)
                if accepts_kwargs or "model" in names:
                    kwargs["model"] = self.model
                return chat(messages, **kwargs)

            # Convention: chat(model, messages, ...) — model is already positional.
            return chat(self.model, messages, **filtered)

        # Uninspectable callable: try model-first, then messages-first.
        try:
            return chat(self.model, messages, **common)
        except TypeError:
            return chat(messages, model=self.model, **common)

    @staticmethod
    def _sanitize_message(raw: Any) -> str:
        """Normalize LLM output: strip fences/quotes, cap the subject at 72 chars."""
        if isinstance(raw, dict):
            raw = raw.get("content") or raw.get("message") or ""
        if not isinstance(raw, str):
            return ""
        text = raw.strip()
        if not text:
            return ""

        # Drop outer code fences and a leading "commit message:"/"Here:"-style
        # prefix BEFORE deciding, so a fenced or prose-wrapped JSON blob is
        # still recognised as JSON rather than leaking into the commit message.
        text = text.strip("`")
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.strip()
        text = re.sub(r"(?i)^(commit\s*message|message|here|answer|output)\s*:\s*", "", text)
        text = text.strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
            text = text[1:-1].strip()

        # If what remains is JSON (e.g. the model echoed its patch envelope),
        # do NOT use it as a commit message -- it leaks the whole patch into
        # git history. Fall back to the patch summary instead.
        if text.startswith("{") or text.startswith("["):
            try:
                json.loads(text)
                return ""
            except (ValueError, TypeError):
                pass

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return ""

        subject = lines[0].rstrip(".").strip()
        if len(subject) > 72:
            truncated = subject[:72].rsplit(" ", 1)[0].rstrip(",;:-")
            subject = truncated or subject[:72]
        body = "\n".join(lines[1:]).strip()
        return f"{subject}\n\n{body}" if body else subject

    def generate_message(self, patch: Any, summary_hint: str = "") -> str:
        """Draft a Conventional Commit message, or fall back to 'update: <summary>'."""
        fallback = f"update: {(getattr(patch, 'summary', '') or '').strip()}"
        if self.llm is None:
            return fallback
        try:
            messages = self._build_messages(patch, summary_hint)
            raw = self._call_chat(messages)
        except Exception:
            return fallback
        message = self._sanitize_message(raw)
        return message or fallback

    # ------------------------------------------------------------------ committing
    def _staged_numstat(self) -> Optional[tuple[int, int]]:
        """Return ``(additions, deletions)`` for the staged diff, or ``None`` if unknown."""
        proc = self._git("diff", "--cached", "--numstat")
        if proc.returncode != 0:
            return None
        additions = deletions = 0
        for line in proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                additions += int(parts[0]) if parts[0] != "-" else 0
                deletions += int(parts[1]) if parts[1] != "-" else 0
            except ValueError:
                continue
        return additions, deletions

    def _staged_paths(self) -> Optional[list[str]]:
        """Return staged paths, or ``None`` when git cannot answer."""
        proc = self._git("diff", "--cached", "--name-only")
        if proc.returncode != 0:
            return None
        return [line for line in proc.stdout.splitlines() if line.strip()]

    def _needs_identity(self) -> list[str]:
        """Return ``-c`` overrides when the repo/user has no commit identity configured."""
        probe = self._git("var", "GIT_AUTHOR_IDENT")
        if probe.returncode == 0:
            return []
        return [
            "-c",
            "user.name=IOC Auto Committer",
            "-c",
            "user.email=ioc-auto-committer@localhost",
        ]

    def commit_patch(
        self,
        patch: Any,
        paths: Optional[list[str]] = None,
        allow_empty: bool = False,
    ) -> Any:
        """Stage ``paths`` (or the whole workspace) and commit with an LLM message.

        Never raises: returns ``GitCommitResult(committed=False, error=...)`` when
        git is missing, the repository cannot be initialized, nothing is staged
        (unless ``allow_empty``), or the commit command fails.
        """
        if not self.enabled:
            return self._result(committed=False, error="git auto-commit is disabled")

        root = self.target_root
        if not root.is_dir():
            return self._result(
                committed=False,
                error=f"target workspace does not exist: {root}",
            )

        try:
            # Did this call create the repository (so the result can report it
            # accurately per-call rather than sticky-true after the first commit)?
            repo_existed = self._is_git_repo()
            if not self.ensure_repo():
                reason = self._diagnose_repo() or self.last_error or "git repository unavailable"
                return self._result(committed=False, error=f"unable to initialize/access git repository at {root}: {reason}", created_repository=not repo_existed)

            message = self.generate_message(patch)

            selected = [str(path) for path in paths] if paths else None
            if selected:
                # Stage exactly the patch files so unrelated untracked/modified
                # files in the workspace are never swept into the commit. Git
                # supports adding untracked files even when the repo has no
                # commits yet (unborn HEAD), so no -A fallback is needed.
                add = self._git("add", "--", *selected)
            else:
                # No paths given: stage every workspace change, including new files.
                add = self._git("add", "-A")
            if add.returncode != 0:
                return self._result(
                    committed=False,
                    error=_error_text(add),
                    message=message,
                )

            staged = self._staged_paths()
            if staged is None:
                return self._result(
                    committed=False,
                    error="unable to inspect staged changes with git",
                    message=message,
                )
            # Capture stats BEFORE committing (the index is clean afterwards).
            stats = self._staged_numstat() or (0, 0)
            additions, deletions = int(stats[0]), int(stats[1])

            commit_args: list[str] = ["commit", "-m", message]
            if not staged and allow_empty:
                commit_args.append("--allow-empty")
            elif not staged:
                # Let git report the real "nothing to commit" error.
                pass

            commit = self._git(*self._needs_identity(), *commit_args)
            if commit.returncode != 0 and not staged and allow_empty:
                # Retry once with an explicitly empty commit (e.g. hook/misc failure
                # that reported no changes).
                commit = self._git(
                    *self._needs_identity(),
                    "commit",
                    "--allow-empty",
                    "-m",
                    message,
                )
            if commit.returncode != 0:
                return self._result(
                    committed=False,
                    error=_error_text(commit),
                    message=message,
                )

            head = self._git("rev-parse", "HEAD")
            if head.returncode != 0:
                return self._result(
                    committed=False,
                    error=_error_text(head),
                    message=message,
                )
            commit_hash = (head.stdout or "").strip()

            touched = selected or _touched_paths(self.target_root)
            return self._result(
                committed=True,
                hash=commit_hash,
                message=message,
                files=touched,
                additions=additions,
                deletions=deletions,
                created_repository=not repo_existed,
            )
        except Exception as exc:  # never let commit_patch raise
            return self._result(
                committed=False,
                error=f"unexpected commit failure: {exc}",
            )

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        """Return ``git status --porcelain`` as a structured dict (never raises)."""
        try:
            proc = self._git("status", "--porcelain")
            if proc.returncode != 0:
                return {
                    "clean": False,
                    "changes": [],
                    "raw": [],
                    "error": _error_text(proc),
                }

            changes: list[dict[str, str]] = []
            raw_lines: list[str] = []
            for line in proc.stdout.splitlines():
                if not line.strip():
                    continue
                raw_lines.append(line)
                code = line[:2]
                path = line[3:].strip()
                if " -> " in path:  # rename/copy: report the destination
                    path = path.split(" -> ", 1)[1].strip()
                changes.append({"code": code, "path": path})

            branch_proc = self._git("rev-parse", "--abbrev-ref", "HEAD")
            branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else ""

            return {
                "clean": not changes,
                "branch": branch,
                "changes": changes,
                "raw": raw_lines,
            }
        except Exception as exc:  # pragma: no cover - defensive
            return {"clean": False, "changes": [], "raw": [], "error": str(exc)}