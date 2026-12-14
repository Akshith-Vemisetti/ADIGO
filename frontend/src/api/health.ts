import { apiRequest } from '@/api/client';
import type { ReadinessResponse } from '@/types/health';

export async function fetchReadinessHealth(): Promise<ReadinessResponse> {
  return apiRequest<ReadinessResponse>('/health/ready', {
    auth: false,
    skipRefresh: true,
  });
}
