"""
Common shared Pydantic schemas.

Provides schemas for pagination, standard error responses, and base models.
"""

from typing import Generic, TypeVar, Any
from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")

class BaseSchema(BaseModel):
    """Base schema for all Pydantic models with from_attributes enabled."""
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class PaginatedResponse(BaseSchema, Generic[T]):
    """Standard paginated response schema."""
    total: int = Field(..., description="Total number of items across all pages")
    page: int = Field(..., description="Current page number (1-indexed)")
    size: int = Field(..., description="Number of items per page")
    items: list[T] = Field(..., description="List of items for the current page")


class ErrorResponse(BaseModel):
    """Standard error response schema."""
    error: str = Field(..., description="Human-readable error message")
    code: str = Field(..., description="Machine-readable error code")
    detail: Any | None = Field(None, description="Optional detailed error context")


class HealthCheckResponse(BaseModel):
    """Schema for health check responses."""
    status: str = Field(..., description="Overall health status", example="healthy")
    version: str = Field(..., description="Application version")
    env: str | None = Field(None, description="Current environment")
    checks: dict[str, Any] | None = Field(None, description="Individual dependency checks")


class WebSocketEvent(BaseModel):
    """Base schema for WebSocket events."""
    event: str = Field(..., description="Event type identifier")
    data: dict[str, Any] = Field(..., description="Event payload data")
