"""Tests for project API endpoints."""

import pytest


@pytest.mark.asyncio
async def test_liveness_check(client):
    """Verify health endpoint returns 200."""
    response = await client.get("/health/live")
    assert response.status_code == 200
    data = response.json()
    assert data["alive"] is True


@pytest.mark.asyncio
async def test_create_project_requires_auth(client):
    """Verify project creation requires authentication."""
    response = await client.post("/api/v1/projects", json={"prompt": "Build a todo app"})
    # Should fail without auth
    assert response.status_code in (401, 403, 501)
