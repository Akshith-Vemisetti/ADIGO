import { useQuery } from '@tanstack/react-query';

import { fetchReadinessHealth } from '@/api/health';
import type { ReadinessResponse } from '@/types/health';

export type HealthIndicatorState = 'checking' | 'operational' | 'unavailable';

export interface HealthStatusView {
  state: HealthIndicatorState;
  label: string;
  data: ReadinessResponse | undefined;
}

export function useReadinessHealth(): HealthStatusView {
  const query = useQuery({
    queryKey: ['health', 'ready'],
    queryFn: fetchReadinessHealth,
    retry: false,
    refetchInterval: 30_000,
    refetchOnWindowFocus: false,
  });

  if (query.isPending) {
    return {
      state: 'checking',
      label: 'Checking services',
      data: undefined,
    };
  }

  if (query.isError || query.data.status !== 'ready') {
    return {
      state: 'unavailable',
      label: 'Backend or dependency unavailable',
      data: query.data,
    };
  }

  return {
    state: 'operational',
    label: 'All systems operational',
    data: query.data,
  };
}
