"""
WebSocket API routes for real-time orchestrator streaming.
"""

import asyncio
import logging
import uuid
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.middleware.auth import decode_jwt
from app.orchestrator.graph import stream_project_events
from app.schemas.common import WebSocketEvent

logger = logging.getLogger(__name__)

router = APIRouter()


async def authenticate_websocket(websocket: WebSocket) -> dict[str, Any] | None:
    """
    Authenticate a WebSocket connection.
    Expects `?token=...` in the query string since browser WebSockets
    cannot easily send Authorization headers.

    Must be called BEFORE websocket.accept(). On failure we accept then
    immediately close — this is required because the ASGI spec does not
    allow sending a close frame on a connection that was never accepted.
    """
    token = websocket.query_params.get("token")
    if not token:
        await websocket.accept()
        await websocket.close(code=1008, reason="Missing token")
        return None

    try:
        return decode_jwt(token)
    except Exception as e:
        logger.debug("WebSocket auth failed: %s", e)
        await websocket.accept()
        await websocket.close(code=1008, reason="Invalid token")
        return None


async def authorize_project_access(
    websocket: WebSocket,
    project_id: str,
    user_sub: str,
) -> bool:
    """
    Verify the authenticated user owns the requested project.
    Returns True if authorized, False (and closes the socket) if not.

    Uses its own short-lived DB session so the WebSocket handler
    does not depend on a request-scoped session.
    """
    from app.db.session import async_session_factory
    from app.db.repositories.project import ProjectRepository

    try:
        async with async_session_factory() as db:
            repo = ProjectRepository(db)
            project = await repo.get(uuid.UUID(project_id))

            if not project:
                await websocket.accept()
                await websocket.close(code=1008, reason="Project not found")
                return False

            if str(project.user_id) != user_sub:
                await websocket.accept()
                await websocket.close(code=1008, reason="Not authorized")
                return False

        return True

    except (ValueError, Exception) as e:
        logger.warning("WebSocket project auth failed: %s", e)
        await websocket.accept()
        await websocket.close(code=1008, reason="Authorization error")
        return False


@router.websocket("/projects/{project_id}/stream")
async def project_event_stream(
    websocket: WebSocket,
    project_id: str,
):
    """
    Stream real-time ProjectState updates from the LangGraph orchestrator.

    The orchestrator yields state snapshots after each node completes.
    This endpoint formats them as WebSocketEvent payloads and pushes to the client.
    """
    # 1. Authenticate (closes socket on failure — no accept yet)
    user_payload = await authenticate_websocket(websocket)
    if not user_payload:
        return

    # 2. Authorize project ownership (closes socket on failure)
    if not await authorize_project_access(websocket, project_id, user_payload["sub"]):
        return

    # 3. Accept the connection now that auth + authz have passed
    await websocket.accept()
    logger.info("WebSocket accepted for project=%s user=%s", project_id, user_payload.get("sub"))

    try:
        # Stream events from LangGraph
        async for chunk in stream_project_events(project_id):
            if isinstance(chunk, dict):
                event = WebSocketEvent(
                    event="state_update",
                    data=chunk
                )
                await websocket.send_json(event.model_dump())
            elif isinstance(chunk, tuple) and len(chunk) == 2:
                node_name, state_snapshot = chunk
                event = WebSocketEvent(
                    event="node_update",
                    data={"node": node_name, "state": state_snapshot}
                )
                await websocket.send_json(event.model_dump())
            else:
                logger.warning("Unknown chunk type from stream_project_events: %s", type(chunk))

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for project=%s", project_id)
    except asyncio.CancelledError:
        logger.info("WebSocket task cancelled for project=%s", project_id)
    except Exception as e:
        logger.exception("Error in project_event_stream for project=%s: %s", project_id, e)
        # Attempt to send error before closing
        try:
            error_event = WebSocketEvent(
                event="error",
                data={"message": "Internal server error during streaming"}
            )
            await websocket.send_json(error_event.model_dump())
            await websocket.close(code=1011)
        except Exception:
            pass
