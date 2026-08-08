"""Invite-only authentication with short-lived access and rotating refresh tokens."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.models import TokenResponse, UserCreate, UserLogin, UserResponse
from src.api.rate_limit import client_ip, enforce_limit
from src.auth.dependencies import get_current_user
from src.auth.security import create_access_token, get_password_hash, token_digest, verify_password
from src.config import get_settings
from src.db.models import Invite, Project, RefreshToken, User
from src.db.session import get_db

router = APIRouter(prefix="/auth", tags=["Authentication"])
settings = get_settings()
REFRESH_COOKIE = "doc_rag_refresh"
CSRF_COOKIE = "doc_rag_csrf"


def _user_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        is_active=user.is_active,
        is_superuser=user.is_superuser,
    )


def _set_session_cookies(response: Response, refresh_token: str, csrf_token: str) -> None:
    secure = settings.environment == "production"
    response.set_cookie(
        REFRESH_COOKIE,
        refresh_token,
        max_age=settings.refresh_token_expire_days * 24 * 60 * 60,
        httponly=True,
        secure=secure,
        samesite="strict",
        path="/auth",
    )
    # Clear the former /auth-scoped CSRF cookie before issuing the corrected
    # root-scoped one, so a browser cannot send two values for the same name.
    response.delete_cookie(CSRF_COOKIE, path="/auth")
    response.set_cookie(
        CSRF_COOKIE,
        csrf_token,
        max_age=settings.refresh_token_expire_days * 24 * 60 * 60,
        httponly=False,
        secure=secure,
        samesite="strict",
        # The frontend is served from `/` and must read this double-submit
        # token before it can call the /auth/refresh endpoint.  A cookie
        # scoped to `/auth` is invisible to document.cookie on the homepage.
        path="/",
    )


def _clear_session_cookies(response: Response) -> None:
    response.delete_cookie(REFRESH_COOKIE, path="/auth")
    response.delete_cookie(CSRF_COOKIE, path="/")
    # Remove CSRF cookies written by releases before the path correction.
    response.delete_cookie(CSRF_COOKIE, path="/auth")


def _require_csrf(request: Request, csrf_cookie: str | None) -> None:
    supplied = request.headers.get("x-csrf-token")
    if not csrf_cookie or not supplied or not secrets.compare_digest(csrf_cookie, supplied):
        raise HTTPException(status_code=403, detail="CSRF validation failed")


async def _create_refresh_token(db: AsyncSession, user_id: str, family_id: str | None = None) -> str:
    raw_token = secrets.token_urlsafe(48)
    db.add(
        RefreshToken(
            user_id=user_id,
            token_hash=token_digest(raw_token),
            family_id=family_id or str(uuid4()),
            expires_at=datetime.now(timezone.utc) + timedelta(days=settings.refresh_token_expire_days),
        )
    )
    return raw_token


def _token_response(user: User) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(data={"sub": user.id, "email": user.email}),
        token_type="bearer",
        user=_user_response(user),
    )


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register_user(user_in: UserCreate, request: Request, db: AsyncSession = Depends(get_db)):
    """Register only with a valid, unredeemed invitation bound to the email."""
    await enforce_limit(request, "registration", client_ip(request), settings.registration_rate_limit, 3600)
    email = str(user_in.email).strip().lower()
    invite = (
        await db.execute(select(Invite).where(Invite.token_hash == token_digest(user_in.invite_token)))
    ).scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if not invite or invite.email != email or invite.redeemed_at is not None or invite.expires_at <= now:
        raise HTTPException(status_code=403, detail="A valid invitation for this email is required")
    existing_user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if existing_user:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="A user with this email address already exists.")

    new_user = User(email=email, hashed_password=get_password_hash(user_in.password), full_name=user_in.full_name)
    new_user.projects.append(Project(name="Default", project_key="default"))
    invite.redeemed_at = now
    db.add(new_user)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Registration could not be completed")
    await db.refresh(new_user)
    return _user_response(new_user)


@router.post("/login", response_model=TokenResponse)
async def login_user(user_in: UserLogin, request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    """Issue an in-memory access token and a rotating HttpOnly refresh cookie."""
    email = str(user_in.email).strip().lower()
    await enforce_limit(request, "login-ip", client_ip(request), settings.login_ip_rate_limit, 15 * 60)
    await enforce_limit(request, "login-email", email, settings.login_email_rate_limit, 15 * 60)
    user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if not user or not verify_password(user_in.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect email or password", headers={"WWW-Authenticate": "Bearer"})
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Inactive user account")
    refresh_token = await _create_refresh_token(db, user.id)
    await db.commit()
    _set_session_cookies(response, refresh_token, secrets.token_urlsafe(32))
    return _token_response(user)


@router.post("/refresh", response_model=TokenResponse)
async def refresh_access_token(
    request: Request,
    response: Response,
    refresh_token: str | None = Cookie(default=None, alias=REFRESH_COOKIE),
    csrf_token: str | None = Cookie(default=None, alias=CSRF_COOKIE),
    db: AsyncSession = Depends(get_db),
):
    _require_csrf(request, csrf_token)
    if not refresh_token:
        raise HTTPException(status_code=401, detail="Refresh session is missing")
    record = (await db.execute(select(RefreshToken).where(RefreshToken.token_hash == token_digest(refresh_token)))).scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if not record or record.expires_at <= now:
        _clear_session_cookies(response)
        raise HTTPException(status_code=401, detail="Refresh session is invalid")
    if record.revoked_at is not None:
        await db.execute(update(RefreshToken).where(RefreshToken.family_id == record.family_id).values(revoked_at=now))
        await db.commit()
        _clear_session_cookies(response)
        raise HTTPException(status_code=401, detail="Refresh session is invalid")
    user = (await db.execute(select(User).where(User.id == record.user_id))).scalar_one_or_none()
    if not user or not user.is_active:
        record.revoked_at = now
        await db.commit()
        _clear_session_cookies(response)
        raise HTTPException(status_code=401, detail="Refresh session is invalid")
    replacement = await _create_refresh_token(db, user.id, record.family_id)
    record.revoked_at = now
    await db.flush()
    replacement_record = (await db.execute(select(RefreshToken).where(RefreshToken.token_hash == token_digest(replacement)))).scalar_one()
    record.replaced_by_id = replacement_record.id
    await db.commit()
    _set_session_cookies(response, replacement, secrets.token_urlsafe(32))
    return _token_response(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout_user(
    request: Request,
    response: Response,
    refresh_token: str | None = Cookie(default=None, alias=REFRESH_COOKIE),
    csrf_token: str | None = Cookie(default=None, alias=CSRF_COOKIE),
    db: AsyncSession = Depends(get_db),
):
    _require_csrf(request, csrf_token)
    if refresh_token:
        record = (await db.execute(select(RefreshToken).where(RefreshToken.token_hash == token_digest(refresh_token)))).scalar_one_or_none()
        if record and record.revoked_at is None:
            record.revoked_at = datetime.now(timezone.utc)
            await db.commit()
    _clear_session_cookies(response)
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.post("/token", response_model=TokenResponse, include_in_schema=False)
async def login_form(
    request: Request,
    response: Response,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
):
    """OAuth2-compatible login. Browser callers receive the same secure refresh session."""
    return await login_user(UserLogin(email=form_data.username, password=form_data.password), request, response, db)


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: User = Depends(get_current_user)):
    return _user_response(current_user)
