"""Authentication request and response schemas."""

from pydantic import BaseModel, EmailStr, Field, field_validator

from app.core.security import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH
from app.schemas.user import UserResponse


class RegisterRequest(BaseModel):
    """User registration request payload."""

    email: EmailStr
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH)
    full_name: str = Field(min_length=1, max_length=100)

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank names."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Full name cannot be empty or whitespace only.")
        return cleaned


class LoginRequest(BaseModel):
    """User login request payload."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)


class AuthTokenResponse(BaseModel):
    """Access token + user profile returned on login and token refresh."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


class LogoutAllResponse(BaseModel):
    """Summary returned after revoking all user refresh sessions."""

    message: str
    revoked_sessions: int
