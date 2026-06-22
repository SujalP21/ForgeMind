"""
Generic async repository — typed CRUD base for all models.

Usage:
    class UserRepository(BaseRepository[User]):
        model = User
"""

from typing import Any, Generic, Sequence, Type, TypeVar
import uuid

from sqlalchemy import func, select, update, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import Base

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """
    Generic async CRUD repository.

    Provides: get, get_or_404, list, create, update, delete, count.
    Subclasses add domain-specific query methods.
    """

    model: Type[ModelT]

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # ─── Read ─────────────────────────────────────────────────────────────────

    async def get(self, id: uuid.UUID) -> ModelT | None:
        """Fetch by primary key. Returns None if not found."""
        result = await self.db.execute(
            select(self.model).where(self.model.id == id)
        )
        return result.scalar_one_or_none()

    async def get_or_404(self, id: uuid.UUID) -> ModelT:
        """Fetch by primary key. Raises ValueError if not found."""
        obj = await self.get(id)
        if obj is None:
            raise ValueError(f"{self.model.__name__} with id={id} not found")
        return obj

    async def list(
        self,
        *,
        offset: int = 0,
        limit: int = 50,
        order_by: Any = None,
        **filters: Any,
    ) -> Sequence[ModelT]:
        """List records with optional equality filters, pagination, and ordering."""
        stmt = select(self.model)
        for col, val in filters.items():
            if val is not None:
                stmt = stmt.where(getattr(self.model, col) == val)
        if order_by is not None:
            stmt = stmt.order_by(order_by)
        stmt = stmt.offset(offset).limit(limit)
        result = await self.db.execute(stmt)
        return result.scalars().all()

    async def count(self, **filters: Any) -> int:
        """Count records matching optional equality filters."""
        stmt = select(func.count()).select_from(self.model)
        for col, val in filters.items():
            if val is not None:
                stmt = stmt.where(getattr(self.model, col) == val)
        result = await self.db.execute(stmt)
        return result.scalar_one()

    # ─── Write ────────────────────────────────────────────────────────────────

    async def create(self, **kwargs: Any) -> ModelT:
        """Create and persist a new record."""
        obj = self.model(**kwargs)
        self.db.add(obj)
        await self.db.flush()
        await self.db.refresh(obj)
        return obj

    async def update(self, id: uuid.UUID, **kwargs: Any) -> ModelT | None:
        """
        Update fields on an existing record.
        Uses RETURNING to avoid an extra SELECT round-trip.
        Returns the updated object, or None if the row was not found.
        """
        result = await self.db.execute(
            update(self.model)
            .where(self.model.id == id)
            .values(**kwargs)
            .returning(self.model)
        )
        return result.scalar_one_or_none()

    async def delete(self, id: uuid.UUID) -> bool:
        """Hard-delete a record. Returns True if row was deleted."""
        result = await self.db.execute(
            delete(self.model).where(self.model.id == id)
        )
        return result.rowcount > 0

    async def bulk_create(self, records: "list[dict[str, Any]]") -> "list[ModelT]":
        """
        Batch-insert multiple records using INSERT … RETURNING.
        Single round-trip regardless of batch size.
        """
        if not records:
            return []
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        result = await self.db.execute(
            pg_insert(self.model).returning(self.model),
            records,
        )
        return list(result.scalars().all())
