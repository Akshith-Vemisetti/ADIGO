import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import {
  deleteDocument,
  listCollectionDocuments,
  reprocessDocument,
  uploadDocuments,
} from '@/api/documents';
import { collectionKeys } from '@/hooks/useCollections';
import type { DocumentListParams, DocumentStatus } from '@/types/document';

const IN_PROGRESS_STATUSES = new Set<DocumentStatus>([
  'uploaded',
  'queued',
  'processing',
  'deleting',
]);

export const documentKeys = {
  all: ['documents'] as const,
  lists: (collectionId: string) => [...documentKeys.all, 'list', collectionId] as const,
  list: (collectionId: string, params: DocumentListParams) =>
    [...documentKeys.lists(collectionId), params] as const,
};

export function useCollectionDocumentsQuery(collectionId: string, params: DocumentListParams) {
  return useQuery({
    queryKey: documentKeys.list(collectionId, params),
    queryFn: ({ signal }) => listCollectionDocuments(collectionId, params, signal),
    enabled: Boolean(collectionId),
    placeholderData: keepPreviousData,
    refetchInterval: (query) => {
      const items = query.state.data?.items ?? [];
      return items.some((doc) => IN_PROGRESS_STATUSES.has(doc.status)) ? 2000 : false;
    },
  });
}

export function useUploadDocumentsMutation(collectionId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (files: File[]) => uploadDocuments(collectionId, files),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: documentKeys.lists(collectionId) }),
        queryClient.invalidateQueries({ queryKey: collectionKeys.detail(collectionId) }),
        queryClient.invalidateQueries({ queryKey: collectionKeys.lists() }),
      ]);
    },
  });
}

export function useReprocessDocumentMutation(collectionId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (documentId: string) => reprocessDocument(documentId),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: documentKeys.lists(collectionId) });
    },
  });
}

export function useDeleteDocumentMutation(collectionId: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (documentId: string) => deleteDocument(documentId),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: documentKeys.lists(collectionId) }),
        queryClient.invalidateQueries({ queryKey: collectionKeys.detail(collectionId) }),
        queryClient.invalidateQueries({ queryKey: collectionKeys.lists() }),
      ]);
    },
  });
}
