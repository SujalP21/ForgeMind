"""
Agent Definition schemas.
"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.db.enums import AgentRole
from app.schemas.common import BaseSchema


class AgentCreate(BaseModel):
    """Schema for registering a new agent."""
    name: str = Field(..., description="Unique agent identifier")
    role: AgentRole = Field(..., description="Functional role category")
    tier: int = Field(2, ge=1, le=5, description="Tier (1=Planning, 2=CodeGen, 3=Review, 4=Delivery, 5=Monitoring)")
    capabilities: list[str] = Field(default_factory=list, description="Task types this agent can handle")
    system_prompt: str = Field(..., description="Full system-level prompt")
    model_preference: str | None = Field(None, description="Primary LLM model")
    model_fallback: str | None = Field(None, description="Fallback model")
    max_concurrency: int = Field(3, gt=0, description="Max parallel invocations")
    is_active: bool = Field(True, description="Whether agent is active")
    is_council_member: bool = Field(False, description="Whether agent is part of Review Council")


class AgentUpdate(BaseModel):
    """Schema for updating an agent definition."""
    capabilities: list[str] | None = Field(None, description="Task types this agent can handle")
    system_prompt: str | None = Field(None, description="Full system-level prompt")
    model_preference: str | None = Field(None, description="Primary LLM model")
    model_fallback: str | None = Field(None, description="Fallback model")
    max_concurrency: int | None = Field(None, gt=0, description="Max parallel invocations")
    is_active: bool | None = Field(None, description="Whether agent is active")
    is_council_member: bool | None = Field(None, description="Whether agent is part of Review Council")


class AgentResponse(BaseSchema):
    """Schema for returning an agent definition."""
    id: UUID = Field(..., description="Agent ID")
    name: str = Field(..., description="Unique agent identifier")
    role: AgentRole = Field(..., description="Functional role category")
    tier: int = Field(..., description="Agent tier")
    capabilities: list[str] = Field(..., description="Task types this agent can handle")
    system_prompt: str = Field(..., description="System prompt")
    prompt_version: int = Field(..., description="Prompt version number")
    model_preference: str | None = Field(None, description="Primary LLM model")
    model_fallback: str | None = Field(None, description="Fallback LLM model")
    max_concurrency: int = Field(..., description="Max parallel invocations")
    is_active: bool = Field(..., description="Whether agent is active")
    is_council_member: bool = Field(..., description="Whether agent is part of Review Council")
