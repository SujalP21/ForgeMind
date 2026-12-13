"""Resolve the project owner's integrations at the point of delivery."""
from uuid import UUID

from app.db.session import async_session_factory
from app.models.user import User
from app.utils.encryption import decrypt_string


async def integration_flags(user_id: str) -> dict[str, bool]:
    async with async_session_factory() as db:
        owner = await db.get(User, UUID(user_id))
        return {"github_enabled": owner.has_github_token, "vercel_enabled": owner.has_vercel_token}


async def owner_token(user_id: str, provider: str) -> str:
    async with async_session_factory() as db:
        owner = await db.get(User, UUID(user_id))
        field = {"github": owner.github_token_encrypted, "vercel": owner.vercel_token_encrypted}[provider]
        if not field:
            raise ValueError(f"The project owner has no {provider} token configured")
        return decrypt_string(field)
