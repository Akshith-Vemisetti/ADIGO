"""Password hashing (Argon2), JWT token operations, and origin verification."""

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal
from urllib.parse import urlparse

import jwt
from fastapi import Request, status
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import AppError

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

_password_hasher = PasswordHash((Argon2Hasher(),))


class TokenPayload(BaseModel):
    """Validated claims extracted from an access or refresh JWT."""

    sub: str
    type: Literal["access", "refresh"]
    jti: str
    iat: datetime
    exp: datetime
    family: str | None = None


def normalize_email(email: str) -> str:
    """Return canonical lowercase, trimmed email address."""
    return email.strip().lower()


def hash_password(plain_password: str) -> str:
    """Hash a password using Argon2 after enforcing safe length bounds."""
    if len(plain_password) < MIN_PASSWORD_LENGTH or len(plain_password.encode("utf-8")) > 512:
        raise AppError(
            code="VALIDATION_ERROR",
            message=(
                f"Password must be between {MIN_PASSWORD_LENGTH} and "
                f"{MAX_PASSWORD_LENGTH} characters."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    return _password_hasher.hash(plain_password)


def verify_and_update_password(plain_password: str, password_hash: str) -> tuple[bool, str | None]:
    """Verify a password against an Argon2 hash, returning an upgraded hash if needed."""
    if not plain_password or len(plain_password) > MAX_PASSWORD_LENGTH:
        return False, None
    try:
        verified, updated_hash = _password_hasher.verify_and_update(plain_password, password_hash)
        return bool(verified), updated_hash
    except Exception:
        return False, None


def hash_token(raw_token: str) -> str:
    """Compute a SHA-256 hex digest of a refresh token for storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_access_token(user_id: str, settings: Settings) -> tuple[str, int]:
    """Generate a short-lived signed JWT access token and return (token, expires_in_seconds)."""
    assert settings.JWT_SECRET_KEY is not None
    now = datetime.now(UTC)
    expires_delta = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    exp = now + expires_delta
    payload = {
        "sub": user_id,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": uuid.uuid4().hex,
    }
    encoded = jwt.encode(
        payload,
        settings.JWT_SECRET_KEY.get_secret_value(),
        algorithm=settings.JWT_ALGORITHM,
    )
    return encoded, int(expires_delta.total_seconds())


def create_refresh_token(user_id: str, family_id: str, settings: Settings) -> tuple[str, datetime]:
    """Generate a rotating signed JWT refresh token and return (token, expires_at)."""
    assert settings.JWT_SECRET_KEY is not None
    now = datetime.now(UTC)
    exp = now + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    payload = {
        "sub": user_id,
        "type": "refresh",
        "family": family_id,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": uuid.uuid4().hex,
    }
    encoded = jwt.encode(
        payload,
        settings.JWT_SECRET_KEY.get_secret_value(),
        algorithm=settings.JWT_ALGORITHM,
    )
    return encoded, exp


def decode_jwt_token(
    token: str,
    expected_type: Literal["access", "refresh"],
    settings: Settings,
) -> TokenPayload:
    """Decode and validate a JWT access or refresh token."""
    assert settings.JWT_SECRET_KEY is not None
    expired_code = "ACCESS_TOKEN_EXPIRED" if expected_type == "access" else "INVALID_REFRESH_TOKEN"
    invalid_code = "INVALID_ACCESS_TOKEN" if expected_type == "access" else "INVALID_REFRESH_TOKEN"
    try:
        raw_payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY.get_secret_value(),
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["sub", "type", "iat", "exp", "jti"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AppError(
            code=expired_code,
            message="Authentication token has expired.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(
            code=invalid_code,
            message="Invalid authentication token.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if raw_payload.get("type") != expected_type:
        raise AppError(
            code=invalid_code,
            message="Invalid token type.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return TokenPayload.model_validate(raw_payload)
    except Exception as exc:
        raise AppError(
            code=invalid_code,
            message="Invalid token claims.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def validate_trusted_origin(request: Request, settings: Settings) -> None:
    """Validate Origin/Referer header on cookie-authenticated endpoints to mitigate CSRF."""
    origin_header = request.headers.get("origin")
    candidate: str | None = None

    if origin_header:
        candidate = origin_header.strip().rstrip("/")
    else:
        referer_header = request.headers.get("referer")
        if referer_header:
            parsed = urlparse(referer_header.strip())
            if parsed.scheme and parsed.netloc:
                candidate = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")

    if candidate is not None and candidate not in settings.trusted_origins:
        raise AppError(
            code="UNTRUSTED_ORIGIN",
            message="Request origin is not permitted for cookie authentication.",
            status_code=status.HTTP_403_FORBIDDEN,
        )
