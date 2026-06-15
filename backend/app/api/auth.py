"""
Authentication and User API routes.
"""

import asyncio
import uuid

import bcrypt
from fastapi import APIRouter, HTTPException, status

from app.db.repositories.user import UserRepository
from app.models.user import User
from app.dependencies import DbDep, CurrentUserDep
from app.middleware.auth import create_access_token
from app.schemas.auth import (
    UserRegister,
    UserLogin,
    Token,
    UserResponse,
    TokenUpdate,
)

router = APIRouter()


# ─── Password helpers (CPU-bound → run in thread pool) ───────────────────────

def _get_password_hash(password: str) -> str:
    """Hash a password using bcrypt (synchronous)."""
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def _verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against its bcrypt hash (synchronous)."""
    return bcrypt.checkpw(
        plain_password.encode("utf-8"),
        hashed_password.encode("utf-8")
    )


async def get_password_hash(password: str) -> str:
    """Hash a password using bcrypt. Runs in a thread to avoid blocking the event loop."""
    return await asyncio.to_thread(_get_password_hash, password)


async def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against its bcrypt hash. Runs in a thread to avoid blocking the event loop."""
    return await asyncio.to_thread(_verify_password, plain_password, hashed_password)


# ─── Routes ──────────────────────────────────────────────────────────────────

@router.post("/register", response_model=Token, status_code=status.HTTP_201_CREATED)
async def register(
    payload: UserRegister,
    db: DbDep,
) -> dict[str, str]:
    """
    Register a new user and return an access token.
    """
    repo = UserRepository(db)
    if await repo.email_exists(payload.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    user = User(
        email=payload.email,
        password_hash=await get_password_hash(payload.password),
    )
    db.add(user)
    # flush (not commit) — writes the row and generates the UUID within the
    # current transaction.  get_db() auto-commits on clean return, so if
    # create_access_token() below raises, the entire transaction rolls back
    # and no orphan user row is persisted.
    await db.flush()
    await db.refresh(user)

    access_token = create_access_token(user_id=str(user.id), extra={"email": user.email})
    return {"access_token": access_token, "token_type": "bearer"}


@router.post("/login", response_model=Token)
async def login(
    payload: UserLogin,
    db: DbDep,
) -> dict[str, str]:
    """
    Authenticate a user and return an access token.
    """
    repo = UserRepository(db)
    user = await repo.get_by_email(payload.email)

    if not user or not await verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(user_id=str(user.id), extra={"email": user.email})
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/me", response_model=UserResponse)
async def get_current_user_profile(
    current_user: CurrentUserDep,
    db: DbDep,
) -> User:
    """
    Get the currently authenticated user's profile.
    """
    repo = UserRepository(db)
    user = await repo.get(uuid.UUID(current_user["sub"]))
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found or deactivated",
        )
    return user


@router.patch("/me/tokens", response_model=UserResponse)
async def update_provider_tokens(
    payload: TokenUpdate,
    current_user: CurrentUserDep,
    db: DbDep,
) -> User:
    """
    Update third-party provider tokens (GitHub, Vercel) for the current user.
    Tokens are stored encrypted at rest.
    """
    from app.utils.encryption import encrypt_string

    repo = UserRepository(db)
    user = await repo.get(uuid.UUID(current_user["sub"]))
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    if payload.github_token is not None:
        encrypted = encrypt_string(payload.github_token)
        await repo.set_github_token(user.id, encrypted)

    if payload.vercel_token is not None:
        encrypted = encrypt_string(payload.vercel_token)
        await repo.set_vercel_token(user.id, encrypted)

    # Refresh the user to return updated has_github_token properties
    await db.refresh(user)
    return user
