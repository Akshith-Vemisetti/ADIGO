import { env } from '@/config/env';
import type { ApiErrorEnvelope } from '@/types/api';

export class ApiError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly requestId: string | undefined;
  public readonly payload: unknown;

  constructor(
    message: string,
    status: number,
    options?: { code?: string; requestId?: string; payload?: unknown },
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = options?.code ?? `HTTP_${String(status)}`;
    this.requestId = options?.requestId;
    this.payload = options?.payload ?? null;
  }
}

interface AuthBridge {
  getAccessToken: () => string | null;
  refreshAccessToken: () => Promise<string | null>;
  onAuthFailure: () => void;
}

let authBridge: AuthBridge | null = null;

export function registerAuthBridge(bridge: AuthBridge | null): void {
  authBridge = bridge;
}

function parseErrorEnvelope(data: unknown, status: number): ApiError {
  if (typeof data === 'object' && data !== null && 'error' in data) {
    const envelope = data as Partial<ApiErrorEnvelope>;
    const detail = envelope.error;
    if (detail && typeof detail.message === 'string') {
      return new ApiError(detail.message, status, {
        code: typeof detail.code === 'string' ? detail.code : `HTTP_${String(status)}`,
        requestId: typeof detail.request_id === 'string' ? detail.request_id : undefined,
        payload: data,
      });
    }
  }
  return new ApiError(`Request failed with status ${String(status)}`, status, { payload: data });
}

export interface ApiRequestOptions extends RequestInit {
  auth?: boolean;
  skipRefresh?: boolean;
}

export async function authenticatedFetch(
  path: string,
  options: ApiRequestOptions = {},
): Promise<Response> {
  const { auth = true, skipRefresh = false, ...init } = options;
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const url = `${env.apiBaseUrl}${normalizedPath}`;

  let requestSignal = init.signal;
  if (requestSignal) {
    try {
      // Guard against cross-realm AbortSignal mismatches (e.g., jsdom + Node undici)
      new Request(url, { signal: requestSignal });
    } catch {
      requestSignal = undefined;
    }
  }

  const execute = async (tokenOverride?: string | null): Promise<Response> => {
    const headers = new Headers(init.headers);
    if (!headers.has('Accept')) {
      headers.set('Accept', 'application/json');
    }
    if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }

    if (auth) {
      const token = tokenOverride !== undefined ? tokenOverride : authBridge?.getAccessToken();
      if (token) {
        headers.set('Authorization', `Bearer ${token}`);
      }
    }

    return fetch(url, {
      ...init,
      signal: requestSignal,
      credentials: 'include',
      headers,
    });
  };

  let response = await execute();

  if (response.status === 401 && auth && !skipRefresh && authBridge) {
    const nextToken = await authBridge.refreshAccessToken();
    if (nextToken) {
      response = await execute(nextToken);
    } else {
      authBridge.onAuthFailure();
    }
  }

  return response;
}

export async function parseErrorResponse(response: Response): Promise<ApiError> {
  const contentType = response.headers.get('content-type') ?? '';
  const isJson = contentType.includes('application/json');
  const data: unknown = isJson ? await response.json().catch(() => null) : null;
  return parseErrorEnvelope(data, response.status);
}

export async function apiRequest<T>(path: string, options: ApiRequestOptions = {}): Promise<T> {
  const response = await authenticatedFetch(path, options);

  if (response.status === 204) {
    return undefined as T;
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  const contentType = response.headers.get('content-type') ?? '';
  const isJson = contentType.includes('application/json');
  const data: unknown = isJson ? await response.json().catch(() => null) : null;
  return data as T;
}
