import { apiRequest } from '@/api/client';
import type { UpdateUserRequest, User } from '@/types/auth';

export async function fetchCurrentUser(): Promise<User> {
  return apiRequest<User>('/auth/me');
}

export async function updateCurrentUser(payload: UpdateUserRequest): Promise<User> {
  return apiRequest<User>('/auth/me', {
    method: 'PATCH',
    body: JSON.stringify(payload),
  });
}
