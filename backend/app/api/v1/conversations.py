"""Protected Phase 4 conversation CRUD, message listing, and SSE streaming routes."""

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.responses import StreamingResponse

from app.api.dependencies.auth import (
    get_app_settings,
    get_chat_service,
    get_conversation_service,
    get_current_user,
)
from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.rate_limit import (
    _get_redis_from_request,
    acquire_duplicate_submit_lock,
    enforce_chat_rate_limits,
)
from app.models.user import UserDocument
from app.schemas.conversation import (
    ConversationListResponse,
    ConversationResponse,
    CreateConversationRequest,
    UpdateConversationRequest,
)
from app.schemas.message import MessageListResponse, StreamMessageRequest
from app.services.chat import ChatService
from app.services.conversations import ConversationService

router = APIRouter(tags=["Conversations & Chat"])


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    status_code=status.HTTP_200_OK,
    summary="List recent conversations owned by the authenticated user",
)
async def list_recent_conversations(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=50),
    current_user: UserDocument = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    """Return paginated recent conversations across the authenticated user's collections."""
    return await conversation_service.list_recent_conversations(
        user_id=current_user.id,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/collections/{collection_id}/conversations",
    response_model=ConversationListResponse,
    status_code=status.HTTP_200_OK,
    summary="List conversations inside a knowledge collection",
)
async def list_collection_conversations(
    collection_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: UserDocument = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    """Return paginated conversations belonging to the authenticated user's collection."""
    return await conversation_service.list_collection_conversations(
        collection_id=collection_id,
        user_id=current_user.id,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/collections/{collection_id}/conversations",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation inside a knowledge collection",
)
async def create_conversation(
    collection_id: str,
    payload: CreateConversationRequest,
    current_user: UserDocument = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    """Create a conversation with validated model selection and completed-document filter."""
    return await conversation_service.create_conversation(
        collection_id=collection_id,
        user_id=current_user.id,
        payload=payload,
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a conversation owned by the current user",
)
async def get_conversation(
    conversation_id: str,
    current_user: UserDocument = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    """Fetch conversation metadata, selected model, and document filter."""
    return await conversation_service.get_conversation(
        conversation_id=conversation_id,
        user_id=current_user.id,
    )


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationResponse,
    status_code=status.HTTP_200_OK,
    summary="Update conversation title, model selection, or document filter",
)
async def update_conversation(
    conversation_id: str,
    payload: UpdateConversationRequest,
    current_user: UserDocument = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationResponse:
    """Modify allowed conversation fields (model changes affect only future responses)."""
    return await conversation_service.update_conversation(
        conversation_id=conversation_id,
        user_id=current_user.id,
        payload=payload,
    )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation and its persisted messages",
)
async def delete_conversation(
    conversation_id: str,
    current_user: UserDocument = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> Response:
    """Delete conversation and messages without modifying documents or Qdrant vectors."""
    await conversation_service.delete_conversation(
        conversation_id=conversation_id,
        user_id=current_user.id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=MessageListResponse,
    status_code=status.HTTP_200_OK,
    summary="List chronological messages and citations in a conversation",
)
async def list_conversation_messages(
    conversation_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    current_user: UserDocument = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> MessageListResponse:
    """Return paginated messages with citations and assistant provider/model metadata."""
    return await conversation_service.list_messages(
        conversation_id=conversation_id,
        user_id=current_user.id,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/conversations/{conversation_id}/messages/stream",
    status_code=status.HTTP_200_OK,
    summary="Submit a question and stream grounded RAG response events over SSE",
)
async def stream_conversation_message(
    conversation_id: str,
    payload: StreamMessageRequest,
    request: Request,
    current_user: UserDocument = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    chat_service: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    """Validate ownership/model, retrieve dense evidence, and stream grounded answer via SSE."""
    await enforce_chat_rate_limits(request, user_id=current_user.id, settings=settings)
    fingerprint = payload.client_message_id or payload.content.strip()
    acquired = await acquire_duplicate_submit_lock(
        redis=_get_redis_from_request(request),
        user_id=current_user.id,
        conversation_id=conversation_id,
        fingerprint=fingerprint,
        ttl_seconds=settings.DUPLICATE_SUBMIT_LOCK_SECONDS,
    )
    if not acquired:
        raise AppError(
            code="DUPLICATE_SUBMISSION",
            message="A matching message is already being processed. Please wait a moment.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(settings.DUPLICATE_SUBMIT_LOCK_SECONDS)},
        )
    conversation, llm_provider = await chat_service.prepare_stream(
        conversation_id=conversation_id,
        user_id=current_user.id,
    )
    request_id = str(getattr(request.state, "request_id", "unknown"))

    return StreamingResponse(
        chat_service.stream_response(
            request=request,
            conversation=conversation,
            llm_provider=llm_provider,
            payload=payload,
            user_id=current_user.id,
            request_id=request_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
