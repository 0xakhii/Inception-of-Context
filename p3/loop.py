"""Part 3 autonomous generate -> sanity -> atomic apply -> validate -> retry/rollback loop."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from p1.scanner import normalize_rel_path, should_index_file
from p1.store import IndexStore
from p1.watcher import EventHub, ProjectWatcher
from p3.atomic import SnapshotManager, apply_patch_atomically
from p3.generator import PatchGenerator
from p3.sanity import validate_patch_sanity
from p3.schemas import AttemptRecord, PatchProposal
from p3.validator import run_validation


class PatchLoopService:
    """Runs up to 3 self-correcting patch attempts with verified byte-for-byte rollback."""

    def __init__(
        self,
        target_root: Path,
        store: IndexStore,
        generator: PatchGenerator,
        *,
        watcher: ProjectWatcher | None = None,
        event_hub: EventHub | None = None,
    ) -> None:
        self.target_root = Path(target_root).resolve()
        self.store = store
        self.generator = generator
        self.watcher = watcher
        self.event_hub = event_hub
        self._run_lock = threading.Lock()

    def _silent_reindex(self, patch: PatchProposal) -> None:
        """Incrementally sync only the files touched by a committed patch."""
        added = updated = relocated = deleted = 0
        for item in patch.files:
            if item.op == "delete":
                res = self.store.remove_file(item.path)
            else:
                abs_path = self.target_root / item.path
                if abs_path.is_file() and should_index_file(
                    abs_path,
                    self.target_root,
                    exclude_paths=[self.store.chroma_dir],
                ):
                    rel = normalize_rel_path(abs_path, self.target_root) or item.path
                    res = self.store.sync_file(abs_path, rel)
                else:
                    continue
            added += res.added
            updated += res.updated
            relocated += res.relocated
            deleted += res.deleted

        if self.event_hub is not None:
            self.event_hub.publish(
                action="modified",
                file_path=", ".join(f.path for f in patch.files),
                added=added,
                updated=updated,
                relocated=relocated,
                deleted=deleted,
                total_chunks=self.store.count(),
                message=f"patch committed ({patch.summary})",
            )

    def _run_unlocked(
        self,
        intent: str,
        *,
        k: int = 5,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        attempts_budget = max(1, min(3, max_attempts))
        snapshot = SnapshotManager(self.target_root, exclude_paths=[self.store.chroma_dir])
        attempts: list[AttemptRecord] = []
        error_history: list[str] = []

        for attempt_no in range(1, attempts_budget + 1):
            prior_feedback = "\n\n".join(error_history)
            try:
                proposal = self.generator.generate(
                    intent,
                    k=k,
                    prior_feedback=prior_feedback,
                )
            except Exception as exc:
                err_msg = f"Patch generation/schema error: {exc}"
                attempts.append(
                    AttemptRecord(
                        attempt=attempt_no,
                        outcome="generation_failed",
                        error=err_msg,
                    )
                )
                error_history.append(f"Attempt {attempt_no}: {err_msg}")
                continue

            sanity = validate_patch_sanity(proposal, self.target_root)
            if not sanity.ok:
                err_msg = "Sanity refusal: " + "; ".join(sanity.reasons)
                attempts.append(
                    AttemptRecord(
                        attempt=attempt_no,
                        outcome="sanity_refused",
                        summary=proposal.summary,
                        patch=proposal,
                        error=err_msg,
                    )
                )
                error_history.append(f"Attempt {attempt_no}: {err_msg}")
                continue

            apply_patch_atomically(proposal, self.target_root, snapshot=snapshot)
            outcome = run_validation(self.target_root, proposal)

            if outcome.passed:
                self._silent_reindex(proposal)
                latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
                attempts.append(
                    AttemptRecord(
                        attempt=attempt_no,
                        outcome="committed",
                        summary=proposal.summary,
                        patch=proposal,
                        validation_command=outcome.command,
                        error="",
                    )
                )
                return {
                    "status": "COMMITTED",
                    "intent": intent,
                    "k": k,
                    "max_attempts": attempts_budget,
                    "attempts": attempts,
                    "final_patch": proposal,
                    "rollback_verified": False,
                    "total_chunks": self.store.count(),
                    "model": self.generator.code_model,
                    "latency_ms": latency_ms,
                }

            # Validation failed -> restore exact baseline immediately before retrying.
            snapshot.restore()
            err_msg = (
                f"Command `{outcome.command}` exited {outcome.exit_code}:\n"
                f"{outcome.output or '(no output)'}"
            )
            attempts.append(
                AttemptRecord(
                    attempt=attempt_no,
                    outcome="validation_failed",
                    summary=proposal.summary,
                    patch=proposal,
                    validation_command=outcome.command,
                    error=err_msg,
                )
            )
            error_history.append(f"Attempt {attempt_no}: {err_msg}")

        snapshot.restore()
        verified = snapshot.verify_manifest()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return {
            "status": "ROLLED_BACK",
            "intent": intent,
            "k": k,
            "max_attempts": attempts_budget,
            "attempts": attempts,
            "final_patch": None,
            "rollback_verified": verified,
            "total_chunks": self.store.count(),
            "model": self.generator.code_model,
            "latency_ms": latency_ms,
        }

    def run(
        self,
        intent: str,
        *,
        k: int = 5,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Run a serialized patch loop while pausing background watcher churn."""
        with self._run_lock:
            if self.watcher is not None:
                with self.watcher.paused():
                    return self._run_unlocked(
                        intent,
                        k=k,
                        max_attempts=max_attempts,
                    )
            return self._run_unlocked(
                intent,
                k=k,
                max_attempts=max_attempts,
            )
