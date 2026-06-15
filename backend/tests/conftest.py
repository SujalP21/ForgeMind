"""
Shared test fixtures for the multi-agent platform.
"""

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest_asyncio.fixture
async def client():
    """Async test client for FastAPI."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def sample_project_prompt():
    """Sample project prompt for testing."""
    return {
        "prompt": "Build a simple todo app with a REST API backend and a clean frontend."
    }


@pytest.fixture
def sample_review_findings():
    """Sample review findings for consensus testing."""
    return [
        {"agent": "reviewer", "severity": "medium", "description": "Missing error handling"},
        {"agent": "security", "severity": "high", "description": "XSS vulnerability in input"},
        {"agent": "qa", "severity": "low", "description": "Missing edge case test"},
        {"agent": "devops", "severity": "low", "description": "Missing .dockerignore"},
    ]
