import type { PaginationMeta } from '@/types/api';

export type DocumentStatus =
  'uploaded' | 'queued' | 'processing' | 'completed' | 'failed' | 'deleting';

export interface ChunkingConfigSnapshot {
  chunk_size_tokens: number;
  chunk_overlap_tokens: number;
  min_chunk_tokens: number;
  model_max_tokens: number;
}

export interface DocumentItem {
  id: string;
  user_id: string;
  collection_id: string;
  original_filename: string;
  file_extension: string;
  mime_type: string;
  file_size_bytes: number;
  checksum_sha256: string;
  page_count: number | null;
  chunk_count: number;
  status: DocumentStatus;
  error_code: string | NoneOrString;
  error_message: string | NoneOrString;
  embedding_provider: string;
  dense_embedding_model: string;
  sparse_embedding_model: string;
  embedding_dimensions: number;
  chunking_config: ChunkingConfigSnapshot;
  created_at: string;
  updated_at: string;
  processing_started_at: string | null;
  processing_completed_at: string | null;
}

type NoneOrString = null;

export interface RejectedUploadItem {
  filename: string;
  code: string;
  message: string;
  existing_document_id?: string | null;
}

export interface DocumentUploadResponse {
  accepted: DocumentItem[];
  rejected: RejectedUploadItem[];
}

export interface DocumentListResponse {
  items: DocumentItem[];
  pagination: PaginationMeta;
}

export interface DocumentListParams {
  page?: number;
  pageSize?: number;
  status?: DocumentStatus;
  sortBy?: 'created_at' | 'updated_at' | 'original_filename';
}

export interface ReprocessResponse {
  document: DocumentItem;
  job: {
    id: string;
    document_id: string;
    status: string;
    attempt: number;
    max_attempts: number;
  };
}
