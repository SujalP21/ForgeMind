"""
Deployment schemas.
"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class DeploymentRequest(BaseModel):
    """Schema for requesting a deployment."""
    project_id: UUID = Field(..., description="Project ID to deploy")
    branch: str = Field("main", description="Branch to deploy")
    environment: str = Field("production", description="Target environment")


class DeploymentResponse(BaseModel):
    """Schema for a deployment result."""
    project_id: UUID = Field(..., description="Project ID")
    deployment_id: str | None = Field(None, description="Vercel or provider deployment ID")
    url: str | None = Field(None, description="Live deployment URL")
    status: str = Field(..., description="Deployment status (READY, ERROR, etc.)")
    provider: str = Field("vercel", description="Deployment provider")
    error: str | None = Field(None, description="Error message if deployment failed")
    logs_url: str | None = Field(None, description="URL to view deployment logs")
