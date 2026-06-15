"""User repository — authentication queries and token management."""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.base import BaseRepository
from app.models.user import User


class UserRepository(BaseRepository[User]):
    model = User

    async def get_by_email(self, email: str) -> User | None:
        """Fetch an active user by email address."""
        result = await self.db.execute(
            select(User)
            .where(User.email == email)
            .where(User.is_active.is_(True))
        )
        return result.scalar_one_or_none()

    async def email_exists(self, email: str) -> bool:
        """Check if an email is already registered."""
        user = await self.get_by_email(email)
        return user is not None

    async def set_github_token(self, user_id: uuid.UUID, encrypted_token: str) -> None:
        """Store (or replace) the user's encrypted GitHub PAT."""
        await self.update(user_id, github_token_encrypted=encrypted_token)

    async def set_vercel_token(self, user_id: uuid.UUID, encrypted_token: str) -> None:
        """Store (or replace) the user's encrypted Vercel token."""
        await self.update(user_id, vercel_token_encrypted=encrypted_token)

    async def deactivate(self, user_id: uuid.UUID) -> None:
        """Soft-disable a user account."""
        await self.update(user_id, is_active=False)
