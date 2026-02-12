"""Schedule endpoints — CRUD for scheduled tasks."""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import logging

from app.core.security import verify_api_token

logger = logging.getLogger(__name__)
router = APIRouter()


class CreateTaskRequest(BaseModel):
    name: str = Field(..., max_length=100)
    prompt: str = Field(..., max_length=5000)
    trigger_type: str = Field(..., pattern=r"^(interval|cron|once)$")
    trigger_config: dict
    model_override: Optional[str] = None


class TaskResponse(BaseModel):
    task_id: str
    name: str
    prompt: str
    trigger_type: str
    trigger_config: dict
    enabled: bool
    model_override: Optional[str]
    created_at: str
    last_run: Optional[str]


@router.get("/schedule")
async def list_tasks(token: str = Depends(verify_api_token)):
    """List all scheduled tasks."""
    from app.scheduling.scheduler import dash_scheduler
    tasks = dash_scheduler.list_tasks()
    return {"tasks": [
        TaskResponse(
            task_id=t.task_id, name=t.name, prompt=t.prompt,
            trigger_type=t.trigger_type, trigger_config=t.trigger_config,
            enabled=t.enabled, model_override=t.model_override,
            created_at=t.created_at, last_run=t.last_run,
        ).model_dump() for t in tasks
    ]}


@router.post("/schedule")
async def create_task(request: CreateTaskRequest, token: str = Depends(verify_api_token)):
    """Create a new scheduled task."""
    from app.scheduling.scheduler import dash_scheduler
    try:
        task = dash_scheduler.create_task(
            name=request.name,
            prompt=request.prompt,
            trigger_type=request.trigger_type,
            trigger_config=request.trigger_config,
            model_override=request.model_override,
        )
        return {"task_id": task.task_id, "name": task.name, "status": "created"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class UpdateTaskRequest(BaseModel):
    name: Optional[str] = None


@router.patch("/schedule/{task_id}")
async def update_task(task_id: str, update: UpdateTaskRequest, token: str = Depends(verify_api_token)):
    """Update task properties (currently just name)."""
    from app.scheduling.scheduler import dash_scheduler
    if update.name is None:
        raise HTTPException(status_code=400, detail="No update fields provided")
    new_name = update.name.strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="Name cannot be empty")
    task = dash_scheduler.rename_task(task_id, new_name)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"success": True, "task_id": task.task_id, "name": task.name}


@router.delete("/schedule/{task_id}")
async def delete_task(task_id: str, token: str = Depends(verify_api_token)):
    """Delete a scheduled task."""
    from app.scheduling.scheduler import dash_scheduler
    if not dash_scheduler.delete_task(task_id):
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task_id, "status": "deleted"}


@router.post("/schedule/{task_id}/toggle")
async def toggle_task(task_id: str, token: str = Depends(verify_api_token)):
    """Enable/disable a scheduled task."""
    from app.scheduling.scheduler import dash_scheduler
    task = dash_scheduler.toggle_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task.task_id, "enabled": task.enabled}


@router.post("/schedule/{task_id}/run")
async def run_task_now(task_id: str, token: str = Depends(verify_api_token)):
    """Run a task immediately (manual trigger)."""
    from app.scheduling.scheduler import dash_scheduler
    result = await dash_scheduler.run_task(task_id)
    if not result:
        raise HTTPException(status_code=404, detail="Task not found")
    return {
        "task_id": task_id,
        "status": result.status,
        "route_used": result.route_used,
        "content": result.content[:500],
        "error": result.error,
    }


@router.get("/schedule/{task_id}/results")
async def get_results(task_id: str, token: str = Depends(verify_api_token)):
    """Get execution history for a task."""
    from app.scheduling.scheduler import dash_scheduler
    results = dash_scheduler.get_results(task_id)
    return {"task_id": task_id, "results": results}
