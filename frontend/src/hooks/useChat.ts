import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import {
  createConversation,
  deleteConversation,
  getConversation,
  listCollectionConversations,
  listConversationMessages,
  listRecentConversations,
  updateConversation,
} from '@/api/conversations';
import type { ConversationListParams } from '@/api/conversations';
import { listLlmModels } from '@/api/llm';
import type { CreateConversationRequest, UpdateConversationRequest } from '@/types/chat';

export const chatKeys = {
  all: ['chat'] as const,
  models: () => [...chatKeys.all, 'models'] as const,
  recentConversations: () => [...chatKeys.all, 'recent-conversations'] as const,
  collectionConversations: (collectionId: string, params?: ConversationListParams) =>
    params
      ? ([...chatKeys.all, 'collection-conversations', collectionId, params] as const)
      : ([...chatKeys.all, 'collection-conversations', collectionId] as const),
  conversationDetail: (conversationId: string) =>
    [...chatKeys.all, 'conversation', conversationId] as const,
  messages: (conversationId: string) => [...chatKeys.all, 'messages', conversationId] as const,
};

export function useLlmModelsQuery(enabled = true) {
  return useQuery({
    queryKey: chatKeys.models(),
    queryFn: ({ signal }) => listLlmModels(signal),
    staleTime: 60_000,
    enabled,
  });
}

export function useRecentConversationsQuery(limit = 6, enabled = true) {
  return useQuery({
    queryKey: [...chatKeys.recentConversations(), limit],
    queryFn: ({ signal }) => listRecentConversations({ page: 1, pageSize: limit }, signal),
    enabled,
  });
}

export function useCollectionConversationsQuery(
  collectionId: string,
  params: ConversationListParams = { page: 1, pageSize: 50 },
) {
  return useQuery({
    queryKey: chatKeys.collectionConversations(collectionId, params),
    queryFn: ({ signal }) => listCollectionConversations(collectionId, params, signal),
    enabled: Boolean(collectionId),
  });
}

export function useConversationDetailQuery(conversationId: string) {
  return useQuery({
    queryKey: chatKeys.conversationDetail(conversationId),
    gcTime: 0,
    queryFn: ({ signal }) => getConversation(conversationId, signal),
    enabled: Boolean(conversationId),
    retry: false,
  });
}

export function useConversationMessagesQuery(conversationId: string) {
  return useQuery({
    queryKey: chatKeys.messages(conversationId),
    gcTime: 0,
    queryFn: ({ signal }) =>
      listConversationMessages(conversationId, { page: 1, pageSize: 100 }, signal),
    enabled: Boolean(conversationId),
  });
}

export function useCreateConversationMutation(collectionId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: CreateConversationRequest = {}) =>
      createConversation(collectionId, payload),
    onSuccess: async (created) => {
      queryClient.setQueryData(chatKeys.conversationDetail(created.id), created);
      await queryClient.invalidateQueries({
        queryKey: chatKeys.collectionConversations(collectionId),
      });
      await queryClient.invalidateQueries({
        queryKey: chatKeys.recentConversations(),
      });
    },
  });
}

export function useUpdateConversationMutation(collectionId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      conversationId,
      payload,
    }: {
      conversationId: string;
      payload: UpdateConversationRequest;
    }) => updateConversation(conversationId, payload),
    onSuccess: async (updated) => {
      queryClient.setQueryData(chatKeys.conversationDetail(updated.id), updated);
      await queryClient.invalidateQueries({
        queryKey: chatKeys.collectionConversations(collectionId),
      });
      await queryClient.invalidateQueries({
        queryKey: chatKeys.recentConversations(),
      });
    },
  });
}

export function useDeleteConversationMutation(collectionId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (conversationId: string) => deleteConversation(conversationId),
    onSuccess: async (_, conversationId) => {
      queryClient.removeQueries({
        type: 'inactive',
        queryKey: chatKeys.conversationDetail(conversationId),
      });
      queryClient.removeQueries({ type: 'inactive', queryKey: chatKeys.messages(conversationId) });
      await queryClient.invalidateQueries({
        queryKey: chatKeys.collectionConversations(collectionId),
      });
      await queryClient.invalidateQueries({
        queryKey: chatKeys.recentConversations(),
      });
    },
  });
}
