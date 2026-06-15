"""
Review schemas.
"""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.db.enums import FindingSeverity, FindingCategory
from app.schemas.common import BaseSchema


class ReviewFindingCreate(BaseModel):
    """Schema for creating a review finding."""
    project_id: UUID = Field(..., description="Owning project ID")
    task_id: UUID = Field(..., description="Review task that produced this finding")
    agent_name: str = Field(..., description="Agent that raised this finding")
    cycle: int = Field(..., description="Review cycle number")
    severity: FindingSeverity = Field(..., description="Finding severity")
    category: FindingCategory | None = Field(None, description="Finding category")
    file_path: str | None = Field(None, description="Relative path to affected file")
    line_range: list[int] | None = Field(None, description="[start_line, end_line] within affected file")
    description: str = Field(..., description="Human-readable description")
    suggested_fix: str | None = Field(None, description="Concrete fix suggestion")
    target_agent: str | None = Field(None, description="Target agent to fix this (frontend/backend/both)")


class ReviewFindingResponse(BaseSchema):
    """Schema for returning a review finding."""
    id: UUID = Field(..., description="Finding ID")
    project_id: UUID = Field(..., description="Owning project ID")
    task_id: UUID = Field(..., description="Review task ID")
    agent_name: str = Field(..., description="Agent that raised this finding")
    cycle: int = Field(..., description="Review cycle number")
    severity: FindingSeverity = Field(..., description="Finding severity")
    category: FindingCategory | None = Field(None, description="Finding category")
    file_path: str | None = Field(None, description="Relative path to affected file")
    line_range: list[int] | None = Field(None, description="[start_line, end_line] within affected file")
    description: str = Field(..., description="Human-readable description")
    suggested_fix: str | None = Field(None, description="Concrete fix suggestion")
    target_agent: str | None = Field(None, description="Target agent to fix this")
    weighted_score: float = Field(..., description="Severity score × agent authority weight")
    created_at: datetime = Field(..., description="When the finding was created")


class ConsensusResult(BaseModel):
    """Schema for Review Council consensus results."""
    project_id: UUID = Field(..., description="Project ID")
    cycle: int = Field(..., description="Review cycle number")
    approved: bool = Field(..., description="Whether the consensus approved the changes")
    total_score: float = Field(..., description="Total consensus score")
    findings: list[ReviewFindingResponse] = Field(default_factory=list, description="All findings from this cycle")
    decision_reason: str = Field(..., description="Explanation of the consensus decision")
