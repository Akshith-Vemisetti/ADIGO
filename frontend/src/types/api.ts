export interface ApiErrorDetail {
  code: string;
  message: string;
  request_id: string;
}

export interface ApiErrorEnvelope {
  error: ApiErrorDetail;
}

export interface PaginationMeta {
  page: number;
  page_size: number;
  total: number;
  total_pages: number;
  has_next: boolean;
  has_prev: boolean;
}
