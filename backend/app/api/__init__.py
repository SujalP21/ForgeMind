"""
Main API router.

Assembles all individual route modules under a single router.
Mounted by main.py at the /api/v1 prefix.

WebSocket routes are kept at the root level (no /api/v1 prefix)
because browser WebSocket clients cannot set custom headers,
so the shorter URL is preferred.
"""

from fastapi import APIRouter

from app.api.auth import router as auth_router
from app.api.projects import router as projects_router
from app.api.agents import router as agents_router
from app.api.llm import router as llm_router

# HTTP API routes — mounted under /api/v1 by main.py
api_router = APIRouter()
api_router.include_router(auth_router, prefix="/auth", tags=["Authentication"])
api_router.include_router(projects_router, prefix="/projects", tags=["Projects"])
api_router.include_router(agents_router, prefix="/agents", tags=["Agents"])
api_router.include_router(llm_router, prefix="/llm", tags=["LLM"])

# WebSocket routes — mounted at /ws by main.py (no /api/v1 prefix)
from app.api.websocket import router as ws_router
