"""Protected LLM model registry endpoint."""

from fastapi import APIRouter, Depends, status

from app.api.dependencies.auth import get_app_settings, get_current_user
from app.core.config import Settings
from app.models.user import UserDocument
from app.schemas.llm import LLMModelInfo
from app.services.llm.registry import list_model_info

router = APIRouter(prefix="/llm", tags=["LLM Models"])


@router.get(
    "/models",
    response_model=list[LLMModelInfo],
    status_code=status.HTTP_200_OK,
    summary="List allowlisted cloud LLM models and safe configuration status",
)
async def get_llm_models(
    _: UserDocument = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> list[LLMModelInfo]:
    """Return strictly allowlisted cloud models without secrets or quota checks."""
    return list_model_info(settings)
