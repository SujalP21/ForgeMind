"""
Deploy Agent — Tier 4: Delivery

Orchestrates Git commits, pushes to GitHub, and triggers Vercel deployments.
Acts as the bridge between GitHubService and DeploymentService.

Architecture reference: Section 3.13
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class DeployInput(AgentInput):
    """Input schema for the Deploy Agent."""
    spec: dict | None = None
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)
    github_token: str = ""           # Decrypted PAT
    vercel_token: str = ""           # Decrypted Vercel token
    repo_url: str = ""
    deployment_phase: str = "initial"  # initial|review_fix|debug_fix


class DeployOutput(AgentOutput):
    """Output schema for the Deploy Agent."""
    commit_sha: str = ""
    repo_url: str = ""
    deployment_url: str = ""
    deployment_id: str = ""
    deployment_status: str = ""
    steps_completed: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class DeployAgent(BaseAgent[DeployInput, DeployOutput]):
    """
    Tier 4: Delivery — Deploy Agent

    Handles the full deployment pipeline:
    1. Create GitHub repo (if needed)
    2. Commit all project files
    3. Push to remote
    4. Trigger Vercel deployment
    5. Return deployment URL
    """

    name: ClassVar[str] = "deploy"
    role: ClassVar[AgentRole] = AgentRole.DEPLOYMENT
    tier: ClassVar[AgentTier] = AgentTier.DELIVERY
    input_schema: ClassVar[type] = DeployInput
    output_schema: ClassVar[type] = DeployOutput

    def get_temperature(self) -> float:
        return 0.0  # Deterministic operations

    def get_max_tokens(self) -> int:
        return 4096

    def get_memory_types(self) -> list[str]:
        return ["deploy_config"]

    def get_memory_query(self, input_data: DeployInput) -> str:
        return "Deployment configuration, Vercel setup, GitHub workflow"

    async def execute(self, input_data: DeployInput) -> DeployOutput:
        """
        Deployment execution — orchestrates git + deploy services.

        This agent delegates to GitHubService and DeploymentService rather
        than calling LLMs, since deployment is deterministic infrastructure work.
        """
        steps: list[str] = []
        commit_sha = ""
        repo_url = input_data.repo_url
        deployment_url = ""
        deployment_id = ""
        deployment_status = ""

        try:
            from app.services.github_service import GitHubService, get_commit_message
            from app.services.deployment_service import DeploymentService

            github = GitHubService()
            deployer = DeploymentService()
            workspace = self.context.workspace_path

            # 1. Init git repo
            await github.init_local_repo(workspace)
            steps.append("git_init")

            # 2. Create remote repo if no URL provided
            if not repo_url and input_data.github_token:
                project_name = "project"
                if input_data.spec:
                    project_name = input_data.spec.get("project_name", "project")

                result = await github.create_repository(
                    name=project_name,
                    user_token=input_data.github_token,
                    description=input_data.spec.get("project_description", "") if input_data.spec else "",
                )
                repo_url = result["clone_url"]
                steps.append("repo_created")

            # 3. Commit files
            commit_message = get_commit_message(input_data.deployment_phase)
            commit_sha = await github.commit_files(
                project_path=workspace,
                message=commit_message,
            )
            steps.append("files_committed")

            # 4. Push to remote
            if repo_url and input_data.github_token:
                await github.push(
                    project_path=workspace,
                    remote_url=repo_url,
                    token=input_data.github_token,
                )
                steps.append("pushed_to_remote")

            # 5. Deploy to Vercel
            if input_data.vercel_token:
                project_name = "project"
                if input_data.spec:
                    project_name = input_data.spec.get("project_name", "project")

                deploy_result = await deployer.deploy_to_vercel(
                    project_path=workspace,
                    project_name=project_name,
                    token=input_data.vercel_token,
                    github_url=repo_url,
                )
                deployment_url = deploy_result.url
                deployment_id = deploy_result.deployment_id
                deployment_status = deploy_result.status
                steps.append("deployed_to_vercel")

            # Store deploy config as memory
            await self.store_memory(
                content=json.dumps({
                    "repo_url": repo_url,
                    "deployment_url": deployment_url,
                    "phase": input_data.deployment_phase,
                    "steps": steps,
                }),
                memory_type=MemoryType.DEPLOY_CONFIG.value,
            )

        except Exception as exc:
            logger.error("deploy: failed at steps=%s error=%s", steps, exc)
            return DeployOutput(
                success=False,
                error=str(exc),
                steps_completed=steps,
                commit_sha=commit_sha,
                repo_url=repo_url,
            )

        logger.info(
            "deploy: completed steps=%s deployment_url=%s",
            steps, deployment_url,
        )

        return DeployOutput(
            commit_sha=commit_sha,
            repo_url=repo_url,
            deployment_url=deployment_url,
            deployment_id=deployment_id,
            deployment_status=deployment_status,
            steps_completed=steps,
        )
