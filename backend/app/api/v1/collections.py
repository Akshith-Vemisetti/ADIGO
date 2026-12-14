"""Protected knowledge collection CRUD API routes."""

from fastapi import APIRouter, Depends, Query, Response, status

from app.api.dependencies.auth import get_collection_service, get_current_user
from app.models.user import UserDocument
from app.repositories.collections import SortField
from app.schemas.collection import (
    CollectionListResponse,
    CollectionResponse,
    CreateCollectionRequest,
    UpdateCollectionRequest,
)
from app.services.collections import CollectionService

router = APIRouter(prefix="/collections", tags=["Collections"])


@router.post(
    "",
    response_model=CollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new knowledge collection",
)
async def create_collection(
    payload: CreateCollectionRequest,
    current_user: UserDocument = Depends(get_current_user),
    collection_service: CollectionService = Depends(get_collection_service),
) -> CollectionResponse:
    """Create a knowledge collection owned by the authenticated user."""
    return await collection_service.create_collection(
        user_id=current_user.id,
        payload=payload,
    )


@router.get(
    "",
    response_model=CollectionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List the current user's knowledge collections",
)
async def list_collections(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=12, ge=1, le=50),
    search: str | None = Query(default=None, max_length=120),
    sort_by: SortField = Query(default="updated_at"),
    current_user: UserDocument = Depends(get_current_user),
    collection_service: CollectionService = Depends(get_collection_service),
) -> CollectionListResponse:
    """Return paginated knowledge collections belonging exclusively to the current user."""
    return await collection_service.list_collections(
        user_id=current_user.id,
        page=page,
        page_size=page_size,
        search=search,
        sort_by=sort_by,
    )


@router.get(
    "/{collection_id}",
    response_model=CollectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a single knowledge collection by ID",
)
async def get_collection(
    collection_id: str,
    current_user: UserDocument = Depends(get_current_user),
    collection_service: CollectionService = Depends(get_collection_service),
) -> CollectionResponse:
    """Retrieve a user-owned knowledge collection."""
    return await collection_service.get_collection(
        collection_id=collection_id,
        user_id=current_user.id,
    )


@router.patch(
    "/{collection_id}",
    response_model=CollectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Update a knowledge collection",
)
async def update_collection(
    collection_id: str,
    payload: UpdateCollectionRequest,
    current_user: UserDocument = Depends(get_current_user),
    collection_service: CollectionService = Depends(get_collection_service),
) -> CollectionResponse:
    """Update permitted fields on a user-owned knowledge collection."""
    return await collection_service.update_collection(
        collection_id=collection_id,
        user_id=current_user.id,
        payload=payload,
    )


@router.delete(
    "/{collection_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a knowledge collection",
)
async def delete_collection(
    collection_id: str,
    current_user: UserDocument = Depends(get_current_user),
    collection_service: CollectionService = Depends(get_collection_service),
) -> Response:
    """Delete a user-owned knowledge collection."""
    await collection_service.delete_collection(
        collection_id=collection_id,
        user_id=current_user.id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
