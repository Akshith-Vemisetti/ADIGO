import { apiRequest } from '@/api/client';
import type {
  AuthTokenResponse,
  LoginRequest,
  LogoutAllResponse,
  RegisterRequest,
  User,
} from '@/types/auth';

export async function registerUser(payload: RegisterRequest): Promise<User> {
  return apiRequest<User>('/auth/register', {
    method: 'POST',
    body: JSON.stringify(payload),
    auth: false,
    skipRefresh: true,
  });
}

export async function loginUser(payload: LoginRequest): Promise<AuthTokenResponse> {
  return apiRequest<AuthTokenResponse>('/auth/login', {
    method: 'POST',
    body: JSON.stringify(payload),
    auth: false,
    skipRefresh: true,
  });
}

export async function refreshSession(): Promise<AuthTokenResponse> {
  return apiRequest<AuthTokenResponse>('/auth/refresh', {
    method: 'POST',
    auth: false,
    skipRefresh: true,
  });
}

export async function logoutSession(): Promise<void> {
  await apiRequest<{ message: string }>('/auth/logout', {
    method: 'POST',
    auth: false,
    skipRefresh: true,
  });
}

export async function logoutAllSessions(): Promise<LogoutAllResponse> {
  return apiRequest<LogoutAllResponse>('/auth/logout-all', {
    method: 'POST',
    skipRefresh: true,
  });
}
