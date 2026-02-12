"""Self-Coding - Aider integration with staging branch safety.

All code changes MUST:
1. Go to a staging branch first
2. Show diff to user
3. Require explicit approval
4. Support one-command rollback
"""

import asyncio
import logging
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)

REPO_PATH = "/app"
STAGING_BRANCH = "dash-staging"


def _is_aider_available() -> bool:
    """Check if aider is installed and on PATH."""
    return shutil.which("aider") is not None


def _is_git_repo(path: str) -> bool:
    """Check if the given path is inside a git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


AIDER_AVAILABLE = _is_aider_available()
GIT_REPO_EXISTS = _is_git_repo(REPO_PATH)


class ChangeStatus(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


@dataclass
class CodeChange:
    """A code change request tracked through the staging workflow."""
    change_id: str
    description: str
    status: ChangeStatus = ChangeStatus.PENDING_APPROVAL
    diff: str = ""
    error: Optional[str] = None
    commit_hash: Optional[str] = None
    original_branch: str = "main"


class AiderManager:
    """Manages self-coding via Aider with a safe staging workflow."""

    def __init__(self):
        self._changes: dict[str, CodeChange] = {}
        self._change_times: dict[str, float] = {}

    def _cleanup_old_changes(self, max_age: float = 3600):
        """Remove changes older than max_age seconds."""
        now = time.monotonic()
        expired = [cid for cid, t in self._change_times.items() if now - t > max_age]
        for cid in expired:
            self._changes.pop(cid, None)
            self._change_times.pop(cid, None)

    # Commands that could damage the repo or escape the sandbox
    _FORBIDDEN_GIT_ARGS = {"push", "remote", "config", "filter-branch", "gc"}

    def _run_git(self, *args: str) -> str:
        """Run a git command in the repo directory (sandboxed)."""
        if args and args[0] in self._FORBIDDEN_GIT_ARGS:
            raise RuntimeError(f"git {args[0]} is not allowed in self-coding sandbox")
        result = subprocess.run(
            ["git"] + list(args),
            cwd=REPO_PATH,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr}")
        return result.stdout.strip()

    def _get_current_branch(self) -> str:
        return self._run_git("rev-parse", "--abbrev-ref", "HEAD")

    async def create_change(self, description: str) -> CodeChange:
        """Create a code change using Aider on a staging branch."""
        self._cleanup_old_changes()
        change_id = f"change-{uuid.uuid4().hex[:8]}"
        change = CodeChange(change_id=change_id, description=description)
        self._changes[change_id] = change
        self._change_times[change_id] = time.monotonic()

        if not AIDER_AVAILABLE:
            change.error = (
                "Self-coding is not available. "
                "The 'aider' package is not installed."
            )
            return change

        if not GIT_REPO_EXISTS:
            change.error = (
                "Self-coding is not available: no git repository found at "
                f"{REPO_PATH}. A git repo is required for the staging workflow."
            )
            return change

        try:
            # Save current branch
            change.original_branch = self._get_current_branch()

            # Create/switch to staging branch
            try:
                self._run_git("checkout", "-b", STAGING_BRANCH)
            except RuntimeError:
                self._run_git("checkout", STAGING_BRANCH)
                # Reset staging to match original branch
                self._run_git("reset", "--hard", change.original_branch)

            # Run Aider with Claude model
            logger.info(f"Running Aider for: {description[:50]}...")
            import os
            env = os.environ.copy()
            env["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY", "")

            proc = await asyncio.create_subprocess_exec(
                "aider",
                "--yes",
                "--no-auto-commits",
                "--model", "anthropic/claude-sonnet-4-5-20250929",
                "--message", description,
                cwd=REPO_PATH,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=300
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise RuntimeError("Aider timed out after 300 seconds")
            result = proc

            if result.returncode != 0:
                change.error = stderr.decode()
                logger.error(f"Aider failed: {change.error}")
            else:
                # Stage and commit changes
                self._run_git("add", "-A")
                try:
                    self._run_git("commit", "-m", f"[DASH staging] {description}")
                    change.commit_hash = self._run_git("rev-parse", "HEAD")
                except RuntimeError:
                    pass  # No changes to commit

            # Get the diff between original and staging
            change.diff = self._run_git("diff", change.original_branch, STAGING_BRANCH)

            if not change.diff:
                change.diff = "(no changes detected)"

        except Exception as e:
            change.error = str(e)
            logger.error(f"Self-coding error: {e}")
        finally:
            # Switch back to original branch
            try:
                self._run_git("checkout", change.original_branch)
            except RuntimeError:
                pass

        return change

    def get_change(self, change_id: str) -> Optional[CodeChange]:
        return self._changes.get(change_id)

    def approve_change(self, change_id: str) -> CodeChange:
        """Approve and merge a staging change into the main branch."""
        change = self._changes.get(change_id)
        if not change:
            raise ValueError(f"Change {change_id} not found")

        if change.status != ChangeStatus.PENDING_APPROVAL:
            raise ValueError(f"Change {change_id} is not pending approval")

        try:
            # Q56: Ensure we're on the correct branch before merging
            current = self._run_git("rev-parse", "--abbrev-ref", "HEAD").strip()
            original = getattr(change, 'original_branch', 'master')
            if current != original:
                self._run_git("checkout", original)
            self._run_git("merge", "--no-ff", STAGING_BRANCH, "-m",
                          f"[DASH] Merge: {change.description[:50]}")
            # Q63: Record the merge commit hash for accurate rollback
            change.commit_hash = self._run_git("rev-parse", "HEAD").strip()
            change.status = ChangeStatus.APPROVED
            logger.info(f"Change {change_id} approved and merged")
        except RuntimeError as e:
            change.error = str(e)
            raise

        return change

    def reject_change(self, change_id: str) -> CodeChange:
        """Reject a staging change (discard the staging branch changes)."""
        change = self._changes.get(change_id)
        if not change:
            raise ValueError(f"Change {change_id} not found")

        change.status = ChangeStatus.REJECTED
        try:
            self._run_git("branch", "-D", STAGING_BRANCH)
        except RuntimeError:
            pass
        logger.info(f"Change {change_id} rejected")
        return change

    def rollback(self, change_id: str) -> CodeChange:
        """Rollback an approved change."""
        change = self._changes.get(change_id)
        if not change:
            raise ValueError(f"Change {change_id} not found")

        if change.status != ChangeStatus.APPROVED or not change.commit_hash:
            raise ValueError(f"Change {change_id} cannot be rolled back")

        try:
            self._run_git("revert", "--no-edit", change.commit_hash)
            change.status = ChangeStatus.ROLLED_BACK
            logger.info(f"Change {change_id} rolled back")
        except RuntimeError as e:
            change.error = str(e)
            raise

        return change


# Singleton instance
aider_manager = AiderManager()
