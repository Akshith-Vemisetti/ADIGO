import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import {
  createCollection,
  deleteCollection,
  getCollection,
  listCollections,
  updateCollection,
} from '@/api/collections';
import type {
  CollectionListParams,
  CreateCollectionRequest,
  UpdateCollectionRequest,
} from '@/types/collection';

export const collectionKeys = {
  all: ['collections'] as const,
  lists: () => [...collectionKeys.all, 'list'] as const,
  list: (params: CollectionListParams) => [...collectionKeys.lists(), params] as const,
  details: () => [...collectionKeys.all, 'detail'] as const,
  detail: (id: string) => [...collectionKeys.details(), id] as const,
};

export function useCollectionsQuery(params: CollectionListParams) {
  return useQuery({
    queryKey: collectionKeys.list(params),
    queryFn: ({ signal }) => listCollections(params, signal),
    placeholderData: keepPreviousData,
  });
}

export function useCollectionDetailQuery(collectionId: string) {
  return useQuery({
    queryKey: collectionKeys.detail(collectionId),
    gcTime: 0,
    queryFn: ({ signal }) => getCollection(collectionId, signal),
    enabled: Boolean(collectionId),
    retry: false,
  });
}

export function useCreateCollectionMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: CreateCollectionRequest) => createCollection(payload),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: collectionKeys.lists() });
    },
  });
}

export function useUpdateCollectionMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      collectionId,
      payload,
    }: {
      collectionId: string;
      payload: UpdateCollectionRequest;
    }) => updateCollection(collectionId, payload),
    onSuccess: async (updated) => {
      queryClient.setQueryData(collectionKeys.detail(updated.id), updated);
      await queryClient.invalidateQueries({ queryKey: collectionKeys.lists() });
    },
  });
}

export function useDeleteCollectionMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (collectionId: string) => deleteCollection(collectionId),
    onSuccess: async (_, collectionId) => {
      queryClient.removeQueries({
        type: 'inactive',
        queryKey: collectionKeys.detail(collectionId),
      });
      await queryClient.invalidateQueries({ queryKey: collectionKeys.lists() });
    },
  });
}
