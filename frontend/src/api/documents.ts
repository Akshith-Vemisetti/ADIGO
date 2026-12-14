import { apiRequest } from '@/api/client';
import type {
  DocumentItem,
  DocumentListParams,
  DocumentListResponse,
  DocumentUploadResponse,
  ReprocessResponse,
} from '@/types/document';

export async function uploadDocuments(
  collectionId: string,
  files: File[],
): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
  }
  return apiRequest<DocumentUploadResponse>(
    `/collections/${encodeURIComponent(collectionId)}/documents`,
    {
      method: 'POST',
      body: formData,
    },
  );
}

export async function listCollectionDocuments(
  collectionId: string,
  params: DocumentListParams = {},
  signal?: AbortSignal,
): Promise<DocumentListResponse> {
  const searchParams = new URLSearchParams();
  if (params.page !== undefined) {
    searchParams.set('page', String(params.page));
  }
  if (params.pageSize !== undefined) {
    searchParams.set('page_size', String(params.pageSize));
  }
  if (params.status) {
    searchParams.set('status', params.status);
  }
  if (params.sortBy) {
    searchParams.set('sort_by', params.sortBy);
  }
  const query = searchParams.toString();
  const basePath = `/collections/${encodeURIComponent(collectionId)}/documents`;
  const path = query ? `${basePath}?${query}` : basePath;
  return apiRequest<DocumentListResponse>(path, { signal });
}

export async function getDocument(documentId: string, signal?: AbortSignal): Promise<DocumentItem> {
  return apiRequest<DocumentItem>(`/documents/${encodeURIComponent(documentId)}`, { signal });
}

export async function reprocessDocument(documentId: string): Promise<ReprocessResponse> {
  return apiRequest<ReprocessResponse>(`/documents/${encodeURIComponent(documentId)}/reprocess`, {
    method: 'POST',
  });
}

export async function deleteDocument(documentId: string): Promise<void> {
  await apiRequest<unknown>(`/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
  });
}
