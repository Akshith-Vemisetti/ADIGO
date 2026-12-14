import { apiRequest } from '@/api/client';
import type {
  Collection,
  CollectionListParams,
  CollectionListResponse,
  CreateCollectionRequest,
  UpdateCollectionRequest,
} from '@/types/collection';

export async function listCollections(
  params: CollectionListParams = {},
  signal?: AbortSignal,
): Promise<CollectionListResponse> {
  const searchParams = new URLSearchParams();
  if (params.page !== undefined) {
    searchParams.set('page', String(params.page));
  }
  if (params.pageSize !== undefined) {
    searchParams.set('page_size', String(params.pageSize));
  }
  if (params.search && params.search.trim()) {
    searchParams.set('search', params.search.trim());
  }
  if (params.sortBy) {
    searchParams.set('sort_by', params.sortBy);
  }

  const query = searchParams.toString();
  const path = query ? `/collections?${query}` : '/collections';
  return apiRequest<CollectionListResponse>(path, { signal });
}

export async function getCollection(
  collectionId: string,
  signal?: AbortSignal,
): Promise<Collection> {
  return apiRequest<Collection>(`/collections/${encodeURIComponent(collectionId)}`, { signal });
}

export async function createCollection(payload: CreateCollectionRequest): Promise<Collection> {
  return apiRequest<Collection>('/collections', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function updateCollection(
  collectionId: string,
  payload: UpdateCollectionRequest,
): Promise<Collection> {
  return apiRequest<Collection>(`/collections/${encodeURIComponent(collectionId)}`, {
    method: 'PATCH',
    body: JSON.stringify(payload),
  });
}

export async function deleteCollection(collectionId: string): Promise<void> {
  await apiRequest<unknown>(`/collections/${encodeURIComponent(collectionId)}`, {
    method: 'DELETE',
  });
}
