"""Protected document upload, status, reprocessing, and deletion API routes."""

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile, status

from app.api.dependencies.auth import get_app_settings, get_current_user, get_document_service
from app.core.config import Settings
from app.core.rate_limit import enforce_upload_rate_limits
from app.models.document import DocumentStatus
from app.models.user import UserDocument
from app.repositories.documents import DocumentSortField
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
    ReprocessResponse,
)
from app.services.documents import DocumentService

router = APIRouter(tags=["Documents"])


@router.post(
    "/collections/{collection_id}/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload one or more documents into a knowledge collection",
)
async def upload_documents(
    collection_id: str,
    request: Request,
    files: list[UploadFile] = File(...),
    current_user: UserDocument = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Validate, store, deduplicate, and enqueue uploaded documents for ingestion."""
    total_bytes = sum(max(0, int(getattr(f, "size", 0) or 0)) for f in files)
    await enforce_upload_rate_limits(
        request, user_id=current_user.id, total_bytes=total_bytes, settings=settings
    )
    return await document_service.upload_documents(
        collection_id=collection_id,
        user_id=current_user.id,
        files=files,
    )


@router.get(
    "/collections/{collection_id}/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List documents in a knowledge collection",
)
async def list_collection_documents(
    collection_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    sort_by: DocumentSortField = Query(default="created_at"),
    current_user: UserDocument = Depends(get_current_user),
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Return paginated documents belonging to the authenticated user's collection."""
    return await document_service.list_documents(
        collection_id=collection_id,
        user_id=current_user.id,
        page=page,
        page_size=page_size,
        status_filter=status_filter,
        sort_by=sort_by,
    )


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Get document metadata and ingestion status",
)
async def get_document(
    document_id: str,
    current_user: UserDocument = Depends(get_current_user),
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Retrieve safe metadata and processing status for a user-owned document."""
    return await document_service.get_document(
        document_id=document_id,
        user_id=current_user.id,
    )


@router.post(
    "/documents/{document_id}/reprocess",
    response_model=ReprocessResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Reprocess an existing document",
)
async def reprocess_document(
    document_id: str,
    request: Request,
    current_user: UserDocument = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    document_service: DocumentService = Depends(get_document_service),
) -> ReprocessResponse:
    """Clear previous vectors and enqueue a fresh ingestion attempt."""
    await enforce_upload_rate_limits(
        request, user_id=current_user.id, total_bytes=0, settings=settings
    )
    return await document_service.reprocess_document(
        document_id=document_id,
        user_id=current_user.id,
    )


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its indexed vectors",
)
async def delete_document(
    document_id: str,
    current_user: UserDocument = Depends(get_current_user),
    document_service: DocumentService = Depends(get_document_service),
) -> Response:
    """Remove Qdrant vectors, stored file, ingestion jobs, and MongoDB document record."""
    await document_service.delete_document(
        document_id=document_id,
        user_id=current_user.id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
