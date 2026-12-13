from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api.agents import update_agent
from app.schemas.agent import AgentUpdate
from app.services.workspace import artifact_path, workspace_mount


def test_artifacts_and_container_mount_are_project_scoped(tmp_path):
    project_id = str(uuid4())
    root = tmp_path / project_id
    root.mkdir()
    assert artifact_path(str(root), "src/main.js") == root / "src" / "main.js"
    with pytest.raises(ValueError):
        artifact_path(str(root), str(tmp_path / "another-project"))
    mount = workspace_mount("/tmp/projects", project_id)
    assert mount["Target"] == "/tmp/projects/" + project_id
    assert mount["VolumeOptions"]["Subpath"] == project_id


async def test_agent_settings_require_an_administrator():
    registry = AsyncMock()
    with pytest.raises(HTTPException) as error:
        await update_agent(uuid4(), AgentUpdate(), registry, {"sub": str(uuid4())})
    assert error.value.status_code == 403
    registry.update_configuration.assert_not_awaited()
