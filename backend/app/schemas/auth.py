"""
Authentication and User schemas.
"""

from typing import Any
from pydantic import BaseModel, EmailStr, Field
from datetime import datetime
from uuid import UUID

from app.schemas.common import BaseSchema


class UserRegister(BaseModel):
    """Schema for user registration."""
    email: EmailStr = Field(..., description="User's email address")
    password: str = Field(..., min_length=8, description="Password (min 8 chars)")


class UserLogin(BaseModel):
    """Schema for user login."""
    email: EmailStr = Field(..., description="User's email address")
    password: str = Field(..., description="User's password")


class Token(BaseModel):
    """Schema for JWT access token response."""
    access_token: str = Field(..., description="JWT access token")
    token_type: str = Field("bearer", description="Token type")


class UserResponse(BaseSchema):
    """Schema for user profile response."""
    id: UUID = Field(..., description="User ID")
    email: EmailStr = Field(..., description="User's email address")
    is_active: bool = Field(..., description="Whether the user account is active")
    has_github_token: bool = Field(..., description="Whether the user has configured a GitHub PAT")
    has_vercel_token: bool = Field(..., description="Whether the user has configured a Vercel token")
    created_at: datetime = Field(..., description="When the user registered")


class TokenUpdate(BaseModel):
    """Schema to update third-party provider tokens."""
    github_token: str | None = Field(None, description="GitHub Personal Access Token")
    vercel_token: str | None = Field(None, description="Vercel Deployment Token")
