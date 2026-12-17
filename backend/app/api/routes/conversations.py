"""Phase 6 Local SQLite Conversation Management API routes."""

from fastapi import APIRouter, Depends, Query

from app.core.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.llm import ConversationCreateRequest, ConversationUpdateRequest
from app.services import llm_service

router = APIRouter(prefix="/conversations", tags=["Local LLM Conversations"])


@router.get("", summary="List persisted local LLM conversations (paginated)")
async def list_conversations(
    page: int = Query(default=1, ge=1, le=500),
    page_size: int = Query(default=30, ge=1, le=100),
    settings: Settings = Depends(get_settings),
):
    return llm_service.list_conversations(settings, page=page, page_size=page_size)


@router.post("", summary="Create a new local LLM conversation thread")
async def create_conversation(
    payload: ConversationCreateRequest = ConversationCreateRequest(),
    settings: Settings = Depends(get_settings),
):
    return llm_service.create_conversation(settings, payload)


@router.delete("", summary="Clear all persisted local conversations")
async def clear_conversations(settings: Settings = Depends(get_settings)):
    return llm_service.clear_all_conversations(settings)


@router.get(
    "/{conversation_id}",
    responses={404: {"model": ErrorResponse}},
    summary="Load one conversation along with its active ordered message history and run metrics",
)
async def get_conversation(conversation_id: str, settings: Settings = Depends(get_settings)):
    return llm_service.get_conversation(settings, conversation_id)


@router.patch(
    "/{conversation_id}",
    responses={404: {"model": ErrorResponse}},
    summary="Rename or update settings on an existing conversation",
)
async def update_conversation(
    conversation_id: str,
    payload: ConversationUpdateRequest,
    settings: Settings = Depends(get_settings),
):
    return llm_service.update_conversation(settings, conversation_id, payload)


@router.delete(
    "/{conversation_id}",
    responses={404: {"model": ErrorResponse}},
    summary="Delete a conversation and cascade-remove its messages",
)
async def delete_conversation(conversation_id: str, settings: Settings = Depends(get_settings)):
    return llm_service.delete_conversation(settings, conversation_id)

