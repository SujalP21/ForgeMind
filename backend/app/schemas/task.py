"""
Task schemas.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.db.enums import TaskType, TaskStatus
from app.schemas.common import BaseSchema


class TaskCreate(BaseModel):
    """Schema for creating a new task."""
    project_id: UUID = Field(..., description="Owning project ID")
    task_type: TaskType = Field(..., description="Type of task to perform")
    agent_id: UUID | None = Field(None, description="Optional specific agent ID to handle this task")
    depends_on: list[UUID] = Field(default_factory=list, description="Task IDs that must complete first")
    parent_task_id: UUID | None = Field(None, description="Optional parent task ID")
    input_context: dict[str, Any] | None = Field(None, description="Context passed to the agent")
    max_retries: int = Field(3, description="Maximum allowed retries before escalation")


class TaskUpdate(BaseModel):
    """Schema for updating a task."""
    status: TaskStatus | None = Field(None, description="Current execution status")
    agent_id: UUID | None = Field(None, description="Agent that handled this task")
    output: dict[str, Any] | None = Field(None, description="Structured output from the agent")
    error: str | None = Field(None, description="Error message if failed")
    attempt: int | None = Field(None, description="Current attempt number")
    started_at: datetime | None = Field(None, description="When agent picked up this task")
    completed_at: datetime | None = Field(None, description="When agent finished")


class TaskResponse(BaseSchema):
    """Schema for returning a task."""
    id: UUID = Field(..., description="Task ID")
    project_id: UUID = Field(..., description="Owning project ID")
    agent_id: UUID | None = Field(None, description="Agent that handled this task")
    depends_on: list[UUID] = Field(..., description="Task IDs that must complete first")
    parent_task_id: UUID | None = Field(None, description="Optional parent task ID")
    task_type: TaskType = Field(..., description="Type of task")
    status: TaskStatus = Field(..., description="Current execution status")
    attempt: int = Field(..., description="Current attempt number")
    max_retries: int = Field(..., description="Maximum allowed retries")
    input_context: dict[str, Any] | None = Field(None, description="Context passed to the agent")
    output: dict[str, Any] | None = Field(None, description="Structured output from the agent")
    error: str | None = Field(None, description="Error message if failed")
    created_at: datetime = Field(..., description="When the task was created")
    started_at: datetime | None = Field(None, description="When agent picked up this task")
    completed_at: datetime | None = Field(None, description="When agent finished")
    duration_ms: float | None = Field(None, description="Duration of the task execution in milliseconds")
