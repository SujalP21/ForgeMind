"""
Project schemas.
"""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.db.enums import ProjectStatus
from app.schemas.common import BaseSchema
from app.schemas.task import TaskResponse


class ProjectCreate(BaseModel):
    """Schema for creating a new project."""
    prompt: str = Field(..., description="Original natural-language prompt submitted by the user")
    llm_provider: str | None = Field(None, description="Explicit LLM provider: 'google', 'openai', 'anthropic'")
    llm_model: str | None = Field(None, description="Explicit LLM model: 'gemini-2.5-flash', 'gpt-4o', etc.")
    routing_mode: Literal["auto", "user_selected"] = Field("auto", description="Routing mode: 'auto' or 'user_selected'")


class ProjectUpdate(BaseModel):
    """Schema for updating a project."""
    status: ProjectStatus | None = Field(None, description="Current state-machine phase")
    current_phase: str | None = Field(None, description="Human-readable current phase label")
    github_url: str | None = Field(None, description="URL to the generated GitHub repository")
    deployment_url: str | None = Field(None, description="Live URL of the deployed application")
    spec: dict[str, Any] | None = Field(None, description="Structured spec")
    architecture: dict[str, Any] | None = Field(None, description="Architecture document")
    api_contract: dict[str, Any] | None = Field(None, description="API contract")
    file_tree: dict[str, Any] | None = Field(None, description="Planned file tree")
    health_status: dict[str, Any] | None = Field(None, description="Post-deployment health report")
    review_cycles: int | None = Field(None, description="Number of review-revision cycles completed")
    debug_attempts: int | None = Field(None, description="Number of debug attempts made")
    local_url: str | None = Field(None, description="Host-accessible URL of the locally-running app")
    verification_mode: str | None = Field(None, description="LOCAL or DEPLOYED")
    browser_test_results: dict[str, Any] | None = Field(None, description="Browser E2E test results")
    browser_status: str | None = Field(None, description="Browser verification status: PASSED, UNVERIFIED, APP_FAILURE")


class ProjectResponse(BaseSchema):
    """Schema for returning a project."""
    id: UUID = Field(..., description="Project ID")
    user_id: UUID = Field(..., description="Owner ID")
    prompt: str = Field(..., description="Original prompt")
    status: ProjectStatus = Field(..., description="Current status")
    current_phase: str | None = Field(None, description="Human-readable current phase label")
    github_url: str | None = Field(None, description="GitHub repository URL")
    deployment_url: str | None = Field(None, description="Deployed application URL")
    spec: dict[str, Any] | None = Field(None, description="Structured spec")
    architecture: dict[str, Any] | None = Field(None, description="Architecture document")
    api_contract: dict[str, Any] | None = Field(None, description="API contract")
    file_tree: dict[str, Any] | None = Field(None, description="Planned file tree")
    health_status: dict[str, Any] | None = Field(None, description="Post-deployment health report")
    local_url: str | None = Field(None, description="Host-accessible URL of the locally-running app")
    verification_mode: str | None = Field(None, description="LOCAL or DEPLOYED")
    browser_test_results: dict[str, Any] | None = Field(None, description="Browser E2E test results")
    browser_status: str | None = Field(None, description="Browser verification status: PASSED, UNVERIFIED, APP_FAILURE")
    llm_provider: str | None = Field(None, description="Selected LLM provider")
    llm_model: str | None = Field(None, description="Selected LLM model")
    routing_mode: str | None = Field(None, description="Routing mode: auto or user_selected")
    llm_preflight_result: dict[str, Any] | None = Field(None, description="LLM preflight validation result")
    review_cycles: int = Field(..., description="Number of review-revision cycles completed")
    debug_attempts: int = Field(..., description="Number of debug attempts made")
    error_message: str | None = None
    total_cost_usd: float = Field(..., description="Total LLM cost accumulated across all tasks")
    created_at: datetime = Field(..., description="When the project was created")
    updated_at: datetime = Field(..., description="When the project was last updated")


class ProjectWithTasksResponse(ProjectResponse):
    """Schema for returning a project with its tasks."""
    tasks: list[TaskResponse] = Field(default_factory=list, description="Tasks associated with the project")


# ─── LLM Preflight / Approval Schemas ────────────────────────────────────────

class PreflightRequest(BaseModel):
    """Schema for standalone preflight validation (before project creation)."""
    provider: str | None = Field(None, description="Provider to check: 'google', 'openai', 'anthropic'")
    model: str | None = Field(None, description="Model to check: 'gemini-2.5-flash', 'gpt-4o', etc.")
    routing_mode: Literal["auto", "user_selected"] = Field("auto", description="Routing mode: 'auto' or 'user_selected'")


class PreflightResponse(BaseModel):
    """Schema for preflight validation result."""
    available: bool
    requested_model: str | None
    requested_provider: str | None
    routing_mode: str
    resolved_model: str | None
    failure_reason: str | None
    failure_detail: str | None
    alternatives: list[dict]
    confidence: str
    checked_at: str


class LLMApprovalRequest(BaseModel):
    """Schema for approving or rejecting an LLM alternative."""
    approved: bool = Field(..., description="True to approve the alternative, False to cancel the project")
    selected_alternative: str | None = Field(
        None,
        description="Canonical model ID of the approved alternative (e.g. 'google/gemini-2.5-flash'). Required when approved=True.",
    )


class LLMSelectionResponse(BaseModel):
    """Schema for returning the current LLM selection for a project."""
    project_id: str
    routing_mode: str
    requested_model: str | None
    requested_provider: str | None
    active_model: str | None
    preflight_result: dict | None
    status: str  # "available" | "waiting_approval" | "cancelled"
