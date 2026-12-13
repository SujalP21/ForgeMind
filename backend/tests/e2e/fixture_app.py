"""Integration-test entry point. Replace model I/O only; never load in production."""
import asyncio
import json
from pathlib import Path

from app.agents.base import _agent_context_var
from unittest.mock import AsyncMock

from app.llm_gateway.gateway import LLMGateway
from app.llm_gateway.providers.openai_compat import OpenAICompatProvider
from app.main import app

HTML = "<!doctype html><html><head><title>Reading list</title></head><body><h1>My reading list</h1></body></html>"
FILES = {
    "index.html": HTML,
    "package.json": json.dumps({"name": "reading-list", "version": "1.0.0", "private": True,
                                "scripts": {"test": "node --test", "start": "node server.js"}}),
    "server.js": """const http = require('node:http');
const fs = require('node:fs');
http.createServer((req, res) => {
  res.setHeader('Content-Type', 'text/html');
  res.end(fs.readFileSync('index.html'));
}).listen(3000, '0.0.0.0');""",
    "test/app.test.js": """const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
test('renders the reading list', () => assert.match(fs.readFileSync('index.html','utf8'), /My reading list/));""",
}


async def generate(self, *, agent_name, **kwargs):
    ctx = _agent_context_var.get()
    workspace = Path(ctx.workspace_path)
    if agent_name == "spec" and "restart fixture" in kwargs["prompt"]:
        marker = workspace / "restart-fixture"
        if not marker.exists():
            marker.touch()
            await asyncio.sleep(120)
    if agent_name == "spec" and "reviewer offline fixture" in kwargs["prompt"]:
        (workspace / "reviewer-offline").touch()
    if (workspace / "reviewer-offline").exists():
        if kwargs.get("preferred_model") != "gpt-4o-mini" or kwargs.get("preferred_provider") != "openai":
            raise AssertionError("Approved project model did not reach the gateway")
        if agent_name == "security":
            raise RuntimeError("Fixture reviewer is offline")
    outputs = {
        "spec": {"project_name": "Reading list", "project_description": "A frontend-only reading list."},
        "architect": {"architecture": {"backend_framework": "none"}, "file_tree": {"files": [
            {"path": name} for name in FILES]}},
        "frontend": {"files": [{"path": name, "content": body} for name, body in FILES.items()]},
        "docs": {"files": [{"path": "README.md", "content": "Run npm start to open the reading list."}]},
    }
    for name in ("reviewer", "qa", "security", "devops"):
        outputs[name] = {"findings": [], "recommendation": "APPROVE"}
    return {"content": json.dumps(outputs[agent_name]), "model": "gpt-4o", "provider": "openai"}


LLMGateway.generate = generate
LLMGateway.embed = AsyncMock(return_value=[0.01] * 1536)
OpenAICompatProvider.check_model = AsyncMock(return_value=True)
OpenAICompatProvider.health_check = AsyncMock(return_value=True)
