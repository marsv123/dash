"""DASH Self-Improvement Engine.

Allows DASH to modify its own codebase, test changes, and commit if healthy.
Uses direct file editing with search-and-replace.
"""

import asyncio
import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

APP_DIR = Path("/app/app")
HEALTH_URL = "http://localhost:8080/health"
RELOAD_WAIT = 3  # seconds to wait for uvicorn reload

# Security: these files cannot be modified by self-improvement
BLOCKED_FILES = {
    "app/main.py",
    "app/config.py",
    "app/core/security.py",
    "app/tools/self_improve.py",
    "docker-compose.yml",
    "Dockerfile",
    "entrypoint.sh",
}

# C5: Prevent concurrent self-improvement runs
_SELF_IMPROVE_LOCK = asyncio.Lock()


def _is_blocked(filepath: str) -> bool:
    """C3: Check if a file path is blocked, resolving traversal attempts."""
    try:
        resolved = (Path("/app") / filepath).resolve()
        for blocked in BLOCKED_FILES:
            if resolved == (Path("/app") / blocked).resolve():
                return True
        # Also block anything outside /app
        if not str(resolved).startswith(str(Path("/app").resolve())):
            return True
        return False
    except (ValueError, OSError):
        return True


async def _atomic_write_file(filepath: str, content: str) -> None:
    """C5: Write file atomically via temp file + rename."""
    dir_name = os.path.dirname(filepath)
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.rename(tmp_path, filepath)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


@dataclass
class ImprovementResult:
    success: bool
    description: str
    files_changed: list[str]
    git_commit: Optional[str] = None
    error: Optional[str] = None
    rollback_commit: Optional[str] = None


def _git(*args: str, cwd: str = "/app") -> str:
    """Run a git command safely without shell=True."""
    result = subprocess.run(
        ["git"] + list(args),
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr}")
    return result.stdout.strip()


async def _wait_for_reload(timeout: float = 15.0) -> bool:
    """Wait for uvicorn to reload and become healthy."""
    await asyncio.sleep(RELOAD_WAIT)

    deadline = time.time() + timeout
    async with httpx.AsyncClient() as client:
        while time.time() < deadline:
            try:
                resp = await client.get(HEALTH_URL, timeout=5.0)
                if resp.status_code == 200:
                    return True
            except (httpx.ConnectError, httpx.ReadTimeout):
                pass
            await asyncio.sleep(1)
    return False


async def _rollback() -> str:
    """Revert uncommitted changes."""
    return await asyncio.to_thread(_git, "checkout", "--", ".")


async def self_improve(
    instruction: str,
    llm_client,
) -> ImprovementResult:
    """Execute a self-improvement cycle.

    1. Plan: Ask LLM what files to change and how
    2. Edit: Apply changes via direct search-and-replace
    3. Reload: Wait for uvicorn hot reload
    4. Test: Hit /health to verify
    5. Commit or Rollback
    """

    # C5: Prevent concurrent self-improvement runs
    async with _SELF_IMPROVE_LOCK:
      return await _self_improve_inner(instruction, llm_client)


async def _self_improve_inner(
    instruction: str,
    llm_client,
) -> ImprovementResult:
    """Inner implementation of self_improve (runs under lock)."""

    # Step 0: Save current state for rollback
    try:
        pre_state = _git("rev-parse", "HEAD")
    except RuntimeError:
        pre_state = None

    # Step 1: Plan the change
    from app.llm.base import LLMRequest

    files = []
    for p in APP_DIR.rglob("*.py"):
        rel = p.relative_to(APP_DIR.parent)
        size = p.stat().st_size
        files.append(f"  {rel} ({size} bytes)")

    html_path = APP_DIR / "templates" / "index.html"
    if html_path.exists():
        files.append(f"  app/templates/index.html ({html_path.stat().st_size} bytes)")

    file_list = "\n".join(sorted(files))

    plan_prompt = f"""You are DASH's self-improvement planner. The user wants this change:

INSTRUCTION: {instruction}

AVAILABLE FILES in app/:
{file_list}

Respond with a JSON object:
{{
    "description": "one-line summary of the change",
    "files_to_modify": ["app/path/to/file.py"],
    "changes": [
        {{
            "file": "app/path/to/file.py",
            "action": "edit",
            "description": "what to change in this file",
            "search": "exact text to find (10-50 chars, must be unique in the file)",
            "replace": "replacement text"
        }}
    ],
    "new_files": [
        {{
            "file": "app/path/to/new_file.py",
            "content": "full file content"
        }}
    ],
    "risk_level": "low|medium|high",
    "test_query": "a simple query to verify the change works (besides /health)"
}}

RULES:
- Keep changes minimal and surgical
- Do NOT modify docker-compose.yml, Dockerfile, or entrypoint.sh
- Do NOT modify app/main.py, app/core/security.py, app/config.py, or app/tools/self_improve.py
- The "search" text MUST be unique in the file — pick a distinctive string
- If the change is too risky or too large, set risk_level: "high" and explain why
"""

    try:
        plan_response = await llm_client.generate(LLMRequest(
            message=plan_prompt,
        ))
    except Exception as e:
        return ImprovementResult(
            success=False,
            description="Failed to plan improvement",
            files_changed=[],
            error=str(e),
        )

    # Parse the plan
    try:
        plan_text = plan_response.content.strip()
        if plan_text.startswith("```"):
            plan_text = plan_text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        plan = json.loads(plan_text)
    except (json.JSONDecodeError, IndexError) as e:
        return ImprovementResult(
            success=False,
            description="Failed to parse improvement plan",
            files_changed=[],
            error=f"JSON parse error: {e}\nRaw: {plan_response.content[:500]}",
        )

    # Safety check
    if plan.get("risk_level") == "high":
        return ImprovementResult(
            success=False,
            description=plan.get("description", "High-risk change rejected"),
            files_changed=[],
            error="Change classified as high-risk. Please apply manually.",
        )

    # Blocked files check (C3: resolves path traversal)
    for change in plan.get("changes", []):
        if _is_blocked(change.get("file", "")):
            return ImprovementResult(
                success=False,
                description="Attempted to modify a protected file",
                files_changed=[],
                error=f"Cannot modify {change['file']} \u2014 security-protected",
            )
    for new_file in plan.get("new_files", []):
        if _is_blocked(new_file.get("file", "")):
            return ImprovementResult(
                success=False,
                description="Attempted to create over a protected file",
                files_changed=[],
                error=f"Cannot overwrite {new_file['file']} \u2014 security-protected",
            )

    # Step 2: Apply changes
    files_changed = []
    try:
        for change in plan.get("changes", []):
            filepath = Path("/app") / change["file"]
            if not filepath.exists():
                logger.warning(f"self_improve: file not found: {filepath}")
                continue

            if change.get("search") and change.get("replace") is not None:
                content = filepath.read_text()
                search = change["search"]
                if search not in content:
                    logger.warning(f"self_improve: search text not found in {filepath}: '{search[:50]}'")
                    continue
                if content.count(search) > 1:
                    logger.warning(f"self_improve: search text not unique in {filepath}: '{search[:50]}'")
                    continue

                new_content = content.replace(search, change["replace"], 1)
                await _atomic_write_file(str(filepath), new_content)
                files_changed.append(change["file"])
                logger.info(f"self_improve: edited {change['file']}")

        # Q42: Block new files in security-sensitive directories
        BLOCKED_DIRS = {"app/core", "app/tools"}

        for new_file in plan.get("new_files", []):
            filepath_str = new_file.get("file", "")
            if _is_blocked(filepath_str):
                return ImprovementResult(
                    success=False, description="Attempted to modify blocked file",
                    files_changed=[], error=f"Cannot create {filepath_str}: blocked",
                )
            parent_dir = str(Path(filepath_str).parent)
            if parent_dir in BLOCKED_DIRS:
                return ImprovementResult(
                    success=False, description="Attempted to create file in protected directory",
                    files_changed=[], error=f"Cannot create files in {parent_dir}",
                )
            if Path(filepath_str).name == "__init__.py":
                return ImprovementResult(
                    success=False, description="Cannot create __init__.py files",
                    files_changed=[], error="__init__.py creation blocked for security",
                )
            filepath = Path("/app") / filepath_str
            filepath.parent.mkdir(parents=True, exist_ok=True)
            await _atomic_write_file(str(filepath), new_file["content"])
            files_changed.append(filepath_str)
            logger.info(f"self_improve: created {filepath_str}")

    except Exception as e:
        await _rollback()
        return ImprovementResult(
            success=False,
            description=plan.get("description", "Unknown change"),
            files_changed=files_changed,
            error=f"Edit failed, rolled back: {e}",
        )

    if not files_changed:
        return ImprovementResult(
            success=False,
            description=plan.get("description", "No changes applied"),
            files_changed=[],
            error="No files were successfully modified",
        )

    # Step 3: Wait for uvicorn reload
    logger.info(f"self_improve: waiting for reload after editing {len(files_changed)} files...")
    healthy = await _wait_for_reload(timeout=20.0)

    if not healthy:
        logger.error("self_improve: health check failed after edit, rolling back")
        await _rollback()
        await _wait_for_reload(timeout=15.0)
        return ImprovementResult(
            success=False,
            description=plan.get("description", "Change broke health check"),
            files_changed=files_changed,
            error="Health check failed after applying changes. Rolled back.",
        )

    # Step 4: Git commit
    try:
        desc = plan.get("description", "self-improvement")
        _git("add", "-A")
        commit_msg = f"self-improve: {desc}"
        _git("commit", "-m", commit_msg)
        commit_hash = _git("rev-parse", "--short", "HEAD")
        logger.info(f"self_improve: committed {commit_hash}: {desc}")
    except RuntimeError as e:
        commit_hash = None
        logger.warning(f"self_improve: commit failed (changes still applied): {e}")

    return ImprovementResult(
        success=True,
        description=plan.get("description", ""),
        files_changed=files_changed,
        git_commit=commit_hash,
        rollback_commit=pre_state,
    )


async def get_improvement_status() -> str:
    """Get recent self-improvement history from git log."""
    try:
        log = await asyncio.to_thread(_git, "log", "--oneline", "-20", "--grep=self-improve")
        if not log:
            return "No self-improvements found in git history."
        return f"**Recent self-improvements:**\n```\n{log}\n```"
    except RuntimeError:
        return "Git log unavailable."


async def rollback_last() -> str:
    """Revert the last self-improvement commit."""
    try:
        last = await asyncio.to_thread(_git, "log", "--oneline", "-1", "--grep=self-improve")
        if not last:
            return "No self-improvement commits found to rollback."

        commit_hash = last.split()[0]
        await asyncio.to_thread(_git, "revert", "--no-edit", commit_hash)
        return f"Rolled back: {last}\nDASH will reload automatically."
    except RuntimeError as e:
        return f"Rollback failed: {e}"
