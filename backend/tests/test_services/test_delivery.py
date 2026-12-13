"""Exercise delivery adapters without user credentials or external writes."""
import json
import subprocess
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from app.config import get_settings
from app.services.deployment_service import DeploymentService
from app.services.github_service import GitHubService, commit_and_push


async def test_publish_verified_source_and_preserve_history(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "sandbox_workspace_root", str(tmp_path))
    project = str(uuid4())
    root = tmp_path / project
    root.mkdir()
    remote = tmp_path / "fixture.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True)
    repository = {"repo_id": 42, "default_branch": "main", "clone_url": str(remote), "repo_url": "https://example.org/fixture"}
    create = AsyncMock(return_value=repository)
    monkeypatch.setattr(GitHubService, "create_repository", create)
    for text in ("first version", "second version"):
        (root / "index.html").write_text(text)
        result = await commit_and_push(project, "fixture")
        assert result["repo_id"] == 42
        assert result["github_url"] == repository["repo_url"]
    assert subprocess.check_output(["git", "--git-dir", str(remote), "rev-list", "--count", "main"]).strip() == b"2"
    assert subprocess.check_output(["git", "--git-dir", str(remote), "show", "main:index.html"]) == b"second version"
    assert not (root / ".git").exists()


@pytest.mark.parametrize("status", ["READY", "ERROR"])
async def test_vercel_deploys_owner_revision_and_preserves_terminal_status(monkeypatch, status):
    client = httpx.AsyncClient
    def handler(request):
        assert request.headers["authorization"] == "Bearer fixture-owner-token"
        if request.method == "POST":
            assert json.loads(request.content)["gitSource"] == {"type": "github", "repoId": 42, "ref": "dev", "sha": "abc123"}
            return httpx.Response(200, json={"id": "fixture-deploy"})
        return httpx.Response(200, json={"readyState": status, "url": "preview.example.org"})

    monkeypatch.setattr(httpx, "AsyncClient", lambda: client(transport=httpx.MockTransport(handler)))
    result = await DeploymentService().deploy_to_vercel(
        ".", "fixture", "fixture-owner-token", "https://example.org/repo", repo_id=42, ref="dev", sha="abc123",
    )
    assert result.status == status
    assert bool(result.url) == (status == "READY")
