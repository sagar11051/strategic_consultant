"""
Sign-in: scrypt password hashes and server-side sessions behind an HttpOnly cookie.

There is no public sign-up. Create accounts with `strategic-consultant create-user`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from collections import defaultdict
from datetime import timedelta
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import delete, select

from strategic_analyst.settings import get_settings
from strategic_analyst.workspace.db import session
from strategic_analyst.workspace.models import Session, User, now

COOKIE = "sc_session"
SESSION_DAYS = 14
_N, _R, _P = 2**15, 8, 1
_MAX_FAILURES, _WINDOW_SECONDS = 8, 15 * 60
_failures: defaultdict[str, list[float]] = defaultdict(list)


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, maxmem=64 * 1024 * 1024)


def hash_password(password: str | None = None) -> str:
    """Hash for storage. With no password, returns a hash nothing can match."""
    salt = secrets.token_bytes(16)
    digest = _scrypt(password if password is not None else secrets.token_hex(32), salt)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    salt, digest = (base64.b64decode(part) for part in stored.split("$"))
    return hmac.compare_digest(_scrypt(password, salt), digest)


_NO_USER_HASH = hash_password()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _throttle(key: str) -> list[float]:
    recent = [t for t in _failures[key] if t > time.monotonic() - _WINDOW_SECONDS]
    _failures[key] = recent
    if len(recent) >= _MAX_FAILURES:
        raise HTTPException(429, "Too many attempts. Wait 15 minutes and try again.")
    return recent


async def authenticate(email: str, password: str, address: str) -> User:
    email = email.strip().lower()
    attempts = _throttle(f"{address}|{email}")
    async with session() as s:
        user = await s.scalar(select(User).where(User.email == email))
    # Hash either way, so timing does not show whether the account exists.
    if not verify_password(password, user.password_hash if user else _NO_USER_HASH) or user is None:
        attempts.append(time.monotonic())
        raise HTTPException(401, "That email and password do not match.")
    _failures.pop(f"{address}|{email}", None)
    return user


async def start_session(user: User, response: Response) -> None:
    token = secrets.token_urlsafe(32)
    async with session() as s:
        await s.execute(delete(Session).where(Session.expires_at < now()))
        s.add(
            Session(
                token_hash=_token_hash(token),
                user_id=user.id,
                expires_at=now() + timedelta(days=SESSION_DAYS),
            )
        )
    response.set_cookie(
        COOKIE,
        token,
        max_age=SESSION_DAYS * 86_400,
        httponly=True,
        samesite="lax",
        secure=get_settings().public_url.startswith("https://"),
    )


async def end_session(request: Request, response: Response) -> None:
    if token := request.cookies.get(COOKIE):
        async with session() as s:
            await s.execute(delete(Session).where(Session.token_hash == _token_hash(token)))
    response.delete_cookie(COOKIE)


async def current_user(request: Request) -> User:
    token = request.cookies.get(COOKIE)
    if token:
        async with session() as s:
            user = await s.scalar(
                select(User)
                .join(Session, Session.user_id == User.id)
                .where(Session.token_hash == _token_hash(token), Session.expires_at > now())
            )
        if user:
            return user
    raise HTTPException(401, "Sign in to continue.")


CurrentUser = Annotated[User, Depends(current_user)]
