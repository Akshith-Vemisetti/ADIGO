import type { PaginationMeta } from '@/types/api';

export type LLMProviderId = 'groq' | 'gemini';

export interface LLMModelInfo {
  provider: LLMProviderId;
  provider_name: string;
  model: string;
  display_name: string;
  description: string;
  configured: boolean;
  is_default: boolean;
  processing: 'cloud';
}

export type MessageRole = 'user' | 'assistant';
export type MessageStatus = 'pending' | 'streaming' | 'completed' | 'failed' | 'cancelled';

export interface CitationItem {
  citation_id: number;
  document_id: string;
  document_name: string;
  chunk_id: string;
  page_number: number | null;
  section: string | null;
  excerpt: string;
  file_type: string;
  source_deleted: boolean;
}

export interface TokenUsage {
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
}

export interface ConversationItem {
  id: string;
  collection_id: string;
  title: string;
  provider: LLMProviderId;
  model: string;
  selected_document_ids: string[];
  message_count: number;
  last_message_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationItem[];
  pagination: PaginationMeta;
}

export interface CreateConversationRequest {
  title?: string;
  provider?: LLMProviderId;
  model?: string;
  selected_document_ids?: string[];
}

export interface UpdateConversationRequest {
  title?: string;
  provider?: LLMProviderId;
  model?: string;
  selected_document_ids?: string[];
}

export interface ChatMessageItem {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  status: MessageStatus;
  provider: LLMProviderId | null;
  model: string | null;
  client_message_id: string | null;
  citations: CitationItem[];
  token_usage: TokenUsage | null;
  latency_ms: number | null;
  error_code: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface MessageListResponse {
  items: ChatMessageItem[];
  pagination: PaginationMeta;
}

export interface StreamSourcePreview {
  citation_id: number;
  document_id: string;
  document_name: string;
  page_number: number | null;
  section: string | null;
  file_type: string;
}

export interface StreamDonePayload {
  message_id: string;
  user_message_id: string;
  content: string;
  provider: LLMProviderId;
  model: string;
  citations: CitationItem[];
  token_usage: TokenUsage | null;
  latency_ms: number | null;
  insufficient_evidence: boolean;
  degraded?: boolean;
}

export interface StreamErrorPayload {
  code: string;
  message: string;
  request_id?: string;
  retry_after_seconds?: number | null;
}

export type StreamStatusStage =
  | 'understanding_question'
  | 'rewriting_query'
  | 'searching_documents'
  | 'fusing_results'
  | 'diversifying_results'
  | 'reranking_evidence'
  | 'loading_memory'
  | 'planning'
  | 'grading_evidence'
  | 'refining_search'
  | 'building_context'
  | 'verifying_answer'
  | 'revising_answer'
  | 'complete'
  | 'generating_answer'
  | 'retrieving'
  | 'generating';

export interface StreamStatusPayload {
  stage: StreamStatusStage;
  provider?: LLMProviderId;
  model?: string;
  degraded?: boolean;
}
