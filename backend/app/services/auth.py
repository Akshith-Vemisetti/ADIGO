"""Authentication, session rotation, and user profile service."""

import uuid
from datetime import datetime

import structlog
from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_jwt_token,
    hash_password,
    hash_token,
    normalize_email,
    verify_and_update_password,
)
from app.models.user import UserDocument
from app.repositories.refresh_sessions import RefreshSessionRepository
from app.repositories.users import UserRepository
from app.schemas.auth import AuthTokenResponse, LoginRequest, RegisterRequest
from app.schemas.user import UpdateUserRequest, UserResponse

logger = structlog.get_logger("app.services.auth")


class AuthService:
    """Handles registration, login, rotating refresh sessions, and profile updates."""

    def __init__(
        self,
        *,
        user_repo: UserRepository,
        session_repo: RefreshSessionRepository,
        settings: Settings,
    ) -> None:
        self._users = user_repo
        self._sessions = session_repo
        self._settings = settings

    async def register(self, payload: RegisterRequest) -> UserResponse:
        """Create a new user account with normalized email and Argon2 password hash."""
        normalized = normalize_email(str(payload.email))
        existing = await self._users.get_by_email_normalized(normalized)
        if existing is not None:
            raise AppError(
                code="EMAIL_ALREADY_REGISTERED",
                message="An account with this email is already registered.",
                status_code=status.HTTP_409_CONFLICT,
            )

        password_hash = hash_password(payload.password)
        user = await self._users.create(
            email=str(payload.email).strip(),
            email_normalized=normalized,
            password_hash=password_hash,
            full_name=payload.full_name,
        )
        logger.info("user_registered", user_id=user.id)
        return UserResponse.model_validate(user)

    async def login(
        self,
        payload: LoginRequest,
        *,
        user_agent: str | None = None,
    ) -> tuple[AuthTokenResponse, str, datetime]:
        """Authenticate credentials and issue access + rotating refresh tokens."""
        normalized = normalize_email(str(payload.email))
        user = await self._users.get_by_email_normalized(normalized)

        if user is None:
            raise AppError(
                code="INVALID_CREDENTIALS",
                message="Invalid email or password.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        verified, upgraded_hash = verify_and_update_password(payload.password, user.password_hash)
        if not verified:
            raise AppError(
                code="INVALID_CREDENTIALS",
                message="Invalid email or password.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        if not user.is_active:
            raise AppError(
                code="INACTIVE_USER",
                message="This account is inactive.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        if upgraded_hash is not None:
            await self._users.update_password_hash(user.id, password_hash=upgraded_hash)

        family_id = uuid.uuid4().hex
        access_token, expires_in = create_access_token(user.id, self._settings)
        refresh_token, refresh_expires_at = create_refresh_token(user.id, family_id, self._settings)

        await self._sessions.create(
            user_id=user.id,
            token_hash=hash_token(refresh_token),
            token_family=family_id,
            expires_at=refresh_expires_at,
            user_agent=user_agent,
        )

        logger.info("user_logged_in", user_id=user.id, token_family=family_id)
        response = AuthTokenResponse(
            access_token=access_token,
            token_type="bearer",
            expires_in=expires_in,
            user=UserResponse.model_validate(user),
        )
        return response, refresh_token, refresh_expires_at

    async def refresh(
        self,
        raw_refresh_token: str | None,
        *,
        user_agent: str | None = None,
    ) -> tuple[AuthTokenResponse, str, datetime]:
        """Validate a refresh cookie, detect reuse, and rotate into a fresh session."""
        if not raw_refresh_token:
            raise AppError(
                code="INVALID_REFRESH_TOKEN",
                message="Refresh token is missing.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        token_payload = decode_jwt_token(raw_refresh_token, "refresh", self._settings)
        token_hash = hash_token(raw_refresh_token)

        consumed = await self._sessions.consume_for_rotation(token_hash)
        if consumed is None:
            existing = await self._sessions.get_by_token_hash(token_hash)
            if existing is not None and existing.revoked_at is not None:
                revoked_count = await self._sessions.revoke_family(existing.token_family)
                logger.warning(
                    "refresh_token_reuse_detected",
                    user_id=existing.user_id,
                    token_family=existing.token_family,
                    revoked_family_sessions=revoked_count,
                )
            raise AppError(
                code="INVALID_REFRESH_TOKEN",
                message="Refresh session is invalid or expired.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        if consumed.user_id != token_payload.sub:
            await self._sessions.revoke_family(consumed.token_family)
            raise AppError(
                code="INVALID_REFRESH_TOKEN",
                message="Refresh session subject mismatch.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        user = await self._users.get_by_id(consumed.user_id)
        if user is None or not user.is_active:
            await self._sessions.revoke_family(consumed.token_family)
            raise AppError(
                code="INACTIVE_USER",
                message="Authenticated account is inactive or unavailable.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        access_token, expires_in = create_access_token(user.id, self._settings)
        new_refresh_token, new_expires_at = create_refresh_token(
            user.id, consumed.token_family, self._settings
        )

        await self._sessions.create(
            user_id=user.id,
            token_hash=hash_token(new_refresh_token),
            token_family=consumed.token_family,
            expires_at=new_expires_at,
            user_agent=user_agent,
        )

        logger.info("refresh_token_rotated", user_id=user.id, token_family=consumed.token_family)
        response = AuthTokenResponse(
            access_token=access_token,
            token_type="bearer",
            expires_in=expires_in,
            user=UserResponse.model_validate(user),
        )
        return response, new_refresh_token, new_expires_at

    async def logout(self, raw_refresh_token: str | None) -> None:
        """Idempotently revoke the current refresh session if present."""
        if not raw_refresh_token:
            return
        token_hash = hash_token(raw_refresh_token)
        revoked = await self._sessions.revoke_by_token_hash(token_hash)
        if revoked:
            logger.info("user_logged_out")

    async def logout_all(self, user: UserDocument) -> int:
        """Revoke all active refresh sessions for the authenticated user."""
        revoked_count = await self._sessions.revoke_all_for_user(user.id)
        logger.info("user_logged_out_all", user_id=user.id, revoked_sessions=revoked_count)
        return revoked_count

    async def update_profile(self, user: UserDocument, payload: UpdateUserRequest) -> UserResponse:
        """Update permitted profile fields for the current user."""
        updated = await self._users.update_profile(user.id, full_name=payload.full_name)
        if updated is None:
            raise AppError(
                code="INVALID_ACCESS_TOKEN",
                message="User account not found.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        logger.info("user_profile_updated", user_id=user.id)
        return UserResponse.model_validate(updated)
