export type DependencyConnectionState = 'connected' | 'unavailable';

export interface ReadinessResponse {
  status: 'ready' | 'degraded';
  services: {
    mongodb: DependencyConnectionState;
    qdrant: DependencyConnectionState;
    redis: DependencyConnectionState;
  };
}

export interface LivenessResponse {
  status: 'ok';
  service: string;
}
