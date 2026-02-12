"""DASH Task Scheduler — APScheduler integration with LangGraph execution."""

import asyncio
import json
import logging
import tempfile
import uuid
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.date import DateTrigger

logger = logging.getLogger(__name__)

SCHEDULES_PATH = Path("/data/schedules.json")
MAX_RESULTS_PER_TASK = 20
MAX_COST_PER_RUN = 5.0
MAX_DAILY_SCHEDULED_COST = 50.0


@dataclass
class TaskResult:
    """Result of a single scheduled task execution."""
    timestamp: str
    status: str           # "success" | "error"
    route_used: str
    content: str           # Truncated to 2000 chars
    tokens_in: int = 0
    tokens_out: int = 0
    error: Optional[str] = None
    cost: float = 0.0


@dataclass
class ScheduledTask:
    """A scheduled task definition."""
    task_id: str
    name: str
    prompt: str
    trigger_type: str      # "interval" | "cron" | "once"
    trigger_config: dict   # e.g. {"hours": 1} or {"hour": 9, "minute": 0}
    enabled: bool = True
    model_override: Optional[str] = None
    created_at: str = ""
    last_run: Optional[str] = None
    results: list[dict] = field(default_factory=list)


_VALID_INTERVAL_KEYS = {"weeks", "days", "hours", "minutes", "seconds"}
_VALID_CRON_KEYS = {"year", "month", "day", "week", "day_of_week", "hour", "minute", "second",
                     "start_date", "end_date", "timezone", "jitter"}
_VALID_ONCE_KEYS = {"run_date", "timezone"}


def _validate_trigger_config(trigger_type: str, config: dict) -> None:
    """H7: Validate trigger configuration before creating a task."""
    if trigger_type == "interval":
        if not config or not any(k in _VALID_INTERVAL_KEYS for k in config):
            raise ValueError(f"Interval trigger needs at least one of: {_VALID_INTERVAL_KEYS}")
        invalid = set(config.keys()) - _VALID_INTERVAL_KEYS
        if invalid:
            raise ValueError(f"Invalid interval keys: {invalid}")
    elif trigger_type == "cron":
        invalid = set(config.keys()) - _VALID_CRON_KEYS
        if invalid:
            raise ValueError(f"Invalid cron keys: {invalid}")
    elif trigger_type == "once":
        if "run_date" not in config:
            raise ValueError("'once' trigger requires 'run_date'")
        invalid = set(config.keys()) - _VALID_ONCE_KEYS
        if invalid:
            raise ValueError(f"Invalid once keys: {invalid}")
    else:
        raise ValueError(f"Unknown trigger type: {trigger_type}")


class DASHScheduler:
    """Manages scheduled tasks with APScheduler backend."""

    def __init__(self):
        self._scheduler = AsyncIOScheduler()
        self._tasks: dict[str, ScheduledTask] = {}
        self._started = False

    # --- Lifecycle ---

    async def start(self):
        """Load tasks from disk and start the scheduler."""
        self._load_tasks()
        for task in self._tasks.values():
            if task.enabled:
                self._register_job(task)
        self._scheduler.start()
        self._started = True
        logger.info(f"Scheduler started with {len(self._tasks)} tasks")

    async def shutdown(self):
        """Shutdown the scheduler and save tasks."""
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._save_tasks()
            logger.info("Scheduler shut down")

    # --- CRUD ---

    def create_task(self, name: str, prompt: str, trigger_type: str,
                    trigger_config: dict, model_override: str = None) -> ScheduledTask:
        """Create a new scheduled task."""
        _validate_trigger_config(trigger_type, trigger_config)
        task_id = f"task-{uuid.uuid4().hex[:8]}"
        task = ScheduledTask(
            task_id=task_id,
            name=name,
            prompt=prompt,
            trigger_type=trigger_type,
            trigger_config=trigger_config,
            model_override=model_override,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._tasks[task_id] = task
        if task.enabled:
            self._register_job(task)
        self._save_tasks()
        logger.info(f"Task created: {task_id} ({name})")
        return task

    def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[ScheduledTask]:
        return list(self._tasks.values())

    def delete_task(self, task_id: str) -> bool:
        task = self._tasks.pop(task_id, None)
        if not task:
            return False
        self._remove_job(task_id)
        self._save_tasks()
        logger.info(f"Task deleted: {task_id}")
        return True

    def toggle_task(self, task_id: str) -> Optional[ScheduledTask]:
        task = self._tasks.get(task_id)
        if not task:
            return None
        task.enabled = not task.enabled
        if task.enabled:
            self._register_job(task)
        else:
            self._remove_job(task_id)
        self._save_tasks()
        return task

    def rename_task(self, task_id: str, new_name: str) -> Optional[ScheduledTask]:
        """Rename a scheduled task."""
        task = self._tasks.get(task_id)
        if not task:
            return None
        task.name = new_name
        self._save_tasks()
        logger.info(f"Task renamed: {task_id} -> {new_name}")
        return task

    def get_results(self, task_id: str) -> list[dict]:
        task = self._tasks.get(task_id)
        if not task:
            return []
        return task.results

    # --- Execution ---

    async def run_task(self, task_id: str) -> Optional[TaskResult]:
        """Run a task immediately (manual trigger)."""
        task = self._tasks.get(task_id)
        if not task:
            return None
        return await self._execute_task(task)

    async def _execute_task(self, task: ScheduledTask) -> TaskResult:
        """Execute a scheduled task through the LangGraph pipeline."""
        from app.orchestration.graph import dash_graph, make_initial_state
        from app.core.cost_tracker import cost_tracker

        logger.info(f"Executing scheduled task: {task.task_id} ({task.name})")

        # Check daily scheduled cost (global across all tasks)
        today = date.today().isoformat()
        daily_cost = sum(
            r.get("cost", 0) or 0
            for t in self._tasks.values()
            for r in (t.results or [])
            if r.get("timestamp", "").startswith(today)
        )
        if daily_cost >= MAX_DAILY_SCHEDULED_COST:
            task_result = TaskResult(
                timestamp=datetime.now(timezone.utc).isoformat(),
                status="error",
                route_used="none",
                content="",
                error=f"Daily scheduled cost limit (${MAX_DAILY_SCHEDULED_COST}) reached",
            )
            task.results.append(asdict(task_result))
            if len(task.results) > MAX_RESULTS_PER_TASK:
                task.results = task.results[-MAX_RESULTS_PER_TASK:]
            task.last_run = task_result.timestamp
            self._save_tasks()
            return task_result

        try:
            initial_state = make_initial_state(
                message=task.prompt,
                model_override=task.model_override,
                file_context=f"[SCHEDULED TASK: {task.name}]",
            )

            # M12: 5-minute timeout for scheduled tasks
            result = await asyncio.wait_for(
                dash_graph.ainvoke(
                    initial_state,
                    config={"configurable": {"thread_id": str(uuid.uuid4())}},
                ),
                timeout=300,
            )

            # Track cost (same as chat.py does after graph execution)
            run_cost = await cost_tracker.track(
                result.get("response_model", "unknown"),
                result.get("input_tokens", 0),
                result.get("output_tokens", 0),
            )

            # Q18: Store full results for long outputs
            full_content = result.get("response_content", "")
            result_file = None
            if len(full_content) > 2000:
                from pathlib import Path as _Path
                results_dir = _Path("/data/scheduled_results")
                results_dir.mkdir(parents=True, exist_ok=True)
                result_file = results_dir / f"{task.task_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
                result_file.write_text(full_content, encoding="utf-8")
                logger.info(f"Scheduled task full result saved to {result_file}")

            content_preview = full_content[:2000]
            if result_file:
                content_preview += f"\n\n[Full result: {result_file.name}]"

            task_result = TaskResult(
                timestamp=datetime.now(timezone.utc).isoformat(),
                status="success",
                route_used=result.get("route_name", "unknown"),
                content=content_preview,
                tokens_in=result.get("input_tokens", 0),
                tokens_out=result.get("output_tokens", 0),
                cost=run_cost,
            )

            if run_cost > MAX_COST_PER_RUN:
                logger.warning(f"Scheduled task {task.task_id} cost ${run_cost:.4f} exceeds per-run limit")

        except asyncio.TimeoutError:
            logger.error(f"Scheduled task {task.task_id} timed out (300s)")
            task_result = TaskResult(
                timestamp=datetime.now(timezone.utc).isoformat(),
                status="error",
                route_used="none",
                content="",
                error="Task timed out after 5 minutes",
            )
        except Exception as e:
            logger.error(f"Scheduled task {task.task_id} failed: {e}")
            task_result = TaskResult(
                timestamp=datetime.now(timezone.utc).isoformat(),
                status="error",
                route_used="none",
                content="",
                error=str(e)[:500],
            )

        # Store result (keep last N)
        task.results.append(asdict(task_result))
        if len(task.results) > MAX_RESULTS_PER_TASK:
            task.results = task.results[-MAX_RESULTS_PER_TASK:]
        task.last_run = task_result.timestamp
        self._save_tasks()

        return task_result

    # --- APScheduler integration ---

    def _build_trigger(self, task: ScheduledTask):
        """Build an APScheduler trigger from task config."""
        if task.trigger_type == "interval":
            return IntervalTrigger(**task.trigger_config)
        elif task.trigger_type == "cron":
            return CronTrigger(**task.trigger_config)
        elif task.trigger_type == "once":
            return DateTrigger(**task.trigger_config)
        else:
            raise ValueError(f"Unknown trigger type: {task.trigger_type}")

    def _register_job(self, task: ScheduledTask):
        """Register a task as an APScheduler job."""
        self._remove_job(task.task_id)  # Remove existing if any
        try:
            trigger = self._build_trigger(task)
            self._scheduler.add_job(
                self._execute_task,
                trigger=trigger,
                args=[task],
                id=task.task_id,
                name=task.name,
                replace_existing=True,
            )
            logger.info(f"Job registered: {task.task_id}")
        except Exception as e:
            logger.error(f"Failed to register job {task.task_id}: {e}")

    def _remove_job(self, task_id: str):
        """Remove a job from the scheduler."""
        try:
            self._scheduler.remove_job(task_id)
        except Exception:
            pass  # Job might not exist

    # --- Persistence ---

    def _load_tasks(self):
        """Load tasks from disk."""
        if not SCHEDULES_PATH.exists():
            return
        try:
            data = json.loads(SCHEDULES_PATH.read_text())
            for task_data in data:
                task = ScheduledTask(**task_data)
                self._tasks[task.task_id] = task
            logger.info(f"Loaded {len(self._tasks)} tasks from disk")
        except Exception as e:
            logger.error(f"Failed to load schedules: {e}")

    def _save_tasks(self):
        """Save tasks to disk (atomic: temp file + rename)."""
        try:
            SCHEDULES_PATH.parent.mkdir(parents=True, exist_ok=True)
            data = [asdict(t) for t in self._tasks.values()]
            fd, tmp_path = tempfile.mkstemp(
                dir=str(SCHEDULES_PATH.parent), suffix=".tmp"
            )
            try:
                with open(fd, "w") as f:
                    json.dump(data, f, indent=2)
                Path(tmp_path).replace(SCHEDULES_PATH)
            except BaseException:
                Path(tmp_path).unlink(missing_ok=True)
                raise
        except Exception as e:
            logger.error(f"Failed to save schedules: {e}")


# Singleton
dash_scheduler = DASHScheduler()
