import { apiRequest } from '@/api/client';
import type { LLMModelInfo } from '@/types/chat';

export async function listLlmModels(signal?: AbortSignal): Promise<LLMModelInfo[]> {
  return apiRequest<LLMModelInfo[]>('/llm/models', { method: 'GET', signal });
}
