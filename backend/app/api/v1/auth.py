"""Authentication and user profile API routes."""

from datetime import datetime

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse

from app.api.dependencies.auth import get_app_settings, get_auth_service, get_current_user
from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.middleware import REQUEST_ID_HEADER
from app.core.rate_limit import enforce_auth_rate_limit
from app.core.security import validate_trusted_origin
from app.models.user import UserDocument
from app.schemas.auth import (
    AuthTokenResponse,
    LoginRequest,
    LogoutAllResponse,
    RegisterRequest,
)
from app.schemas.common import MessageResponse
from app.schemas.user import UpdateUserRequest, UserResponse
from app.services.auth import AuthService

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _set_refresh_cookie(
    response: Response,
    *,
    token: str,
    expires_at: datetime,
    settings: Settings,
) -> None:
    """Attach the HttpOnly rotating refresh cookie to the response."""
    response.set_cookie(
        key=settings.REFRESH_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=bool(settings.COOKIE_SECURE),
        samesite=settings.COOKIE_SAMESITE,
        path=settings.refresh_cookie_path,
        domain=settings.COOKIE_DOMAIN,
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
        expires=expires_at,
    )


def _clear_refresh_cookie(response: Response, settings: Settings) -> None:
    """Expire and remove the refresh cookie from the client."""
    response.delete_cookie(
        key=settings.REFRESH_COOKIE_NAME,
        path=settings.refresh_cookie_path,
        domain=settings.COOKIE_DOMAIN,
        secure=bool(settings.COOKIE_SECURE),
        httponly=True,
        samesite=settings.COOKIE_SAMESITE,
    )


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: RegisterRequest,
    request: Request,
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Create a new user account and return safe user metadata."""
    if not settings.PUBLIC_REGISTRATION_ENABLED:
        raise AppError(
            code="REGISTRATION_DISABLED",
            message="Public registration is disabled on this deployment.",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    await enforce_auth_rate_limit(request, settings, action="register")
    return await auth_service.register(payload)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and issue access + refresh tokens",
)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    """Verify credentials, return a short-lived access JWT, and set HttpOnly refresh cookie."""
    await enforce_auth_rate_limit(request, settings, action="login")
    user_agent = request.headers.get("user-agent")
    token_response, refresh_token, refresh_expires_at = await auth_service.login(
        payload, user_agent=user_agent
    )
    _set_refresh_cookie(
        response,
        token=refresh_token,
        expires_at=refresh_expires_at,
        settings=settings,
    )
    return token_response


@router.post(
    "/refresh",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Rotate refresh token cookie and issue a new access token",
)
async def refresh_session(
    request: Request,
    response: Response,
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> Response | AuthTokenResponse:
    """Rotate the HttpOnly refresh cookie and return a fresh short-lived access JWT."""
    await enforce_auth_rate_limit(request, settings, action="refresh")
    validate_trusted_origin(request, settings)
    raw_refresh = request.cookies.get(settings.REFRESH_COOKIE_NAME)
    user_agent = request.headers.get("user-agent")

    try:
        token_response, new_refresh, new_expires_at = await auth_service.refresh(
            raw_refresh, user_agent=user_agent
        )
    except AppError as exc:
        request_id = str(getattr(request.state, "request_id", "unknown"))
        error_response = JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": request_id,
                }
            },
            headers={**exc.headers, REQUEST_ID_HEADER: request_id},
        )
        _clear_refresh_cookie(error_response, settings)
        return error_response

    _set_refresh_cookie(
        response,
        token=new_refresh,
        expires_at=new_expires_at,
        settings=settings,
    )
    return token_response


@router.post(
    "/logout",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke current refresh session and clear cookie",
)
async def logout(
    request: Request,
    response: Response,
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> MessageResponse:
    """Idempotently revoke the active refresh session and clear the cookie."""
    validate_trusted_origin(request, settings)
    raw_refresh = request.cookies.get(settings.REFRESH_COOKIE_NAME)
    await auth_service.logout(raw_refresh)
    _clear_refresh_cookie(response, settings)
    return MessageResponse(message="Logged out successfully.")


@router.post(
    "/logout-all",
    response_model=LogoutAllResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke all active refresh sessions for the current user",
)
async def logout_all(
    request: Request,
    response: Response,
    current_user: UserDocument = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> LogoutAllResponse:
    """Revoke every active refresh session owned by the authenticated user."""
    await enforce_auth_rate_limit(request, settings, action="logout_all")
    validate_trusted_origin(request, settings)
    revoked_count = await auth_service.logout_all(current_user)
    _clear_refresh_cookie(response, settings)
    return LogoutAllResponse(
        message="All active sessions have been revoked.",
        revoked_sessions=revoked_count,
    )


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get the authenticated user's profile",
)
async def get_me(
    current_user: UserDocument = Depends(get_current_user),
) -> UserResponse:
    """Return safe profile details for the currently authenticated user."""
    return UserResponse.model_validate(current_user)


@router.patch(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Update permitted profile fields for the current user",
)
async def update_me(
    payload: UpdateUserRequest,
    current_user: UserDocument = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Update safe profile fields (currently full_name) for the authenticated user."""
    return await auth_service.update_profile(current_user, payload)
