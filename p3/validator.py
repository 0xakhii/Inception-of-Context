"""Configurable ioc.config.yml validation runner with timeout protection."""

from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from p3.schemas import PatchProposal

DEFAULT_VALIDATION_COMMAND = "python -m py_compile {files}"
DEFAULT_TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 4000


@dataclass(frozen=True)
class ValidationOutcome:
    """Result of executing the target project's validation command."""

    passed: bool
    command: str
    exit_code: int
    output: str


def load_validation_config(target_root: Path) -> tuple[str, int]:
    """Load validation_command and timeout_seconds from ioc.config.yml if present."""
    cfg_path = Path(target_root).resolve() / "ioc.config.yml"
    if not cfg_path.is_file():
        return DEFAULT_VALIDATION_COMMAND, DEFAULT_TIMEOUT_SECONDS

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return DEFAULT_VALIDATION_COMMAND, DEFAULT_TIMEOUT_SECONDS

    if not isinstance(raw, dict):
        return DEFAULT_VALIDATION_COMMAND, DEFAULT_TIMEOUT_SECONDS

    validation_section = raw.get("validation")
    if isinstance(validation_section, dict):
        cmd = validation_section.get("command") or raw.get("validation_command")
        timeout = validation_section.get("timeout_seconds") or raw.get("timeout_seconds")
    else:
        cmd = raw.get("validation_command") or raw.get("command")
        timeout = raw.get("timeout_seconds")

    cmd_str = str(cmd).strip() if cmd else DEFAULT_VALIDATION_COMMAND
    try:
        timeout_sec = max(1, min(120, int(timeout))) if timeout is not None else DEFAULT_TIMEOUT_SECONDS
    except (TypeError, ValueError):
        timeout_sec = DEFAULT_TIMEOUT_SECONDS
    return cmd_str, timeout_sec


def build_validation_command(
    template: str,
    patch: PatchProposal,
    target_root: Path,
) -> str:
    """Expand {files} safely with shell-quoted touched paths on disk."""
    root = Path(target_root).resolve()
    touched = [
        item.path
        for item in patch.files
        if item.op in ("create", "modify") and (root / item.path).is_file()
    ]

    if "{files}" not in template:
        return template

    if "py_compile" in template:
        py_files = [p for p in touched if p.endswith(".py")]
        if py_files:
            quoted = " ".join(shlex.quote(p) for p in py_files)
            return template.replace("{files}", quoted)
        # If no .py files remain (e.g. README edit or delete-only patch), avoid empty py_compile arg.
        cleaned = re.sub(
            r"python(?:3)?\s+-m\s+py_compile\s+\{files\}\s*(?:&&\s*)?",
            "",
            template,
        ).strip()
        return cleaned or "true"

    quoted = " ".join(shlex.quote(p) for p in touched) if touched else ""
    return template.replace("{files}", quoted).strip() or "true"


def run_validation(target_root: Path, patch: PatchProposal) -> ValidationOutcome:
    """Execute the configured validation hook in target_root and capture stdout/stderr."""
    root = Path(target_root).resolve()
    template, timeout_sec = load_validation_config(root)
    command = build_validation_command(template, patch, root)

    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        stdout, stderr = proc.communicate()
        combined = ((stdout or "") + "\n" + (stderr or "")).strip()
        msg = f"Validation command timed out after {timeout_sec}s."
        if combined:
            msg = f"{msg}\n{combined}"
        return ValidationOutcome(
            passed=False,
            command=command,
            exit_code=124,
            output=msg[-MAX_OUTPUT_CHARS:],
        )

    combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
    return ValidationOutcome(
        passed=(proc.returncode == 0),
        command=command,
        exit_code=int(proc.returncode or 0),
        output=combined[-MAX_OUTPUT_CHARS:],
    )
