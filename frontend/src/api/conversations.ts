import { apiRequest } from '@/api/client';
import type {
  ConversationItem,
  ConversationListResponse,
  CreateConversationRequest,
  MessageListResponse,
  UpdateConversationRequest,
} from '@/types/chat';

export interface ConversationListParams {
  page?: number;
  pageSize?: number;
}

export async function listRecentConversations(
  params: ConversationListParams = {},
  signal?: AbortSignal,
): Promise<ConversationListResponse> {
  const search = new URLSearchParams();
  if (params.page) {
    search.set('page', String(params.page));
  }
  if (params.pageSize) {
    search.set('page_size', String(params.pageSize));
  }
  const qs = search.toString();
  return apiRequest<ConversationListResponse>(`/conversations${qs ? `?${qs}` : ''}`, {
    method: 'GET',
    signal,
  });
}

export async function listCollectionConversations(
  collectionId: string,
  params: ConversationListParams = {},
  signal?: AbortSignal,
): Promise<ConversationListResponse> {
  const search = new URLSearchParams();
  if (params.page) {
    search.set('page', String(params.page));
  }
  if (params.pageSize) {
    search.set('page_size', String(params.pageSize));
  }
  const qs = search.toString();
  return apiRequest<ConversationListResponse>(
    `/collections/${encodeURIComponent(collectionId)}/conversations${qs ? `?${qs}` : ''}`,
    { method: 'GET', signal },
  );
}

export async function createConversation(
  collectionId: string,
  payload: CreateConversationRequest = {},
): Promise<ConversationItem> {
  return apiRequest<ConversationItem>(
    `/collections/${encodeURIComponent(collectionId)}/conversations`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

export async function getConversation(
  conversationId: string,
  signal?: AbortSignal,
): Promise<ConversationItem> {
  return apiRequest<ConversationItem>(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'GET',
    signal,
  });
}

export async function updateConversation(
  conversationId: string,
  payload: UpdateConversationRequest,
): Promise<ConversationItem> {
  return apiRequest<ConversationItem>(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'PATCH',
    body: JSON.stringify(payload),
  });
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await apiRequest<undefined>(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
}

export async function listConversationMessages(
  conversationId: string,
  params: ConversationListParams = {},
  signal?: AbortSignal,
): Promise<MessageListResponse> {
  const search = new URLSearchParams();
  if (params.page) {
    search.set('page', String(params.page));
  }
  if (params.pageSize) {
    search.set('page_size', String(params.pageSize));
  }
  const qs = search.toString();
  return apiRequest<MessageListResponse>(
    `/conversations/${encodeURIComponent(conversationId)}/messages${qs ? `?${qs}` : ''}`,
    { method: 'GET', signal },
  );
}
