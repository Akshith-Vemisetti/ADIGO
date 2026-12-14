import type { PaginationMeta } from '@/types/api';

export type CollectionSortField = 'updated_at' | 'created_at' | 'name';

export interface Collection {
  id: string;
  user_id: string;
  name: string;
  description: string | null;
  document_count: number;
  created_at: string;
  updated_at: string;
}

export interface CreateCollectionRequest {
  name: string;
  description?: string | null;
}

export interface UpdateCollectionRequest {
  name?: string;
  description?: string | null;
}

export interface CollectionListResponse {
  items: Collection[];
  pagination: PaginationMeta;
}

export interface CollectionListParams {
  page?: number;
  pageSize?: number;
  search?: string;
  sortBy?: CollectionSortField;
}
