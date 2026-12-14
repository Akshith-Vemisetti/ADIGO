import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useState, type ReactNode } from 'react';

import { loginUser, logoutAllSessions, logoutSession, registerUser } from '@/api/auth';
import { registerAuthBridge } from '@/api/client';
import { AuthContext } from '@/context/authContextInstance';
import { authSession, type AuthSnapshot } from '@/context/authSession';
import type { LoginRequest, RegisterRequest, User } from '@/types/auth';

// Register the module-scoped bridge once so StrictMode unmount/remount never detaches it.
registerAuthBridge({
  getAccessToken: () => authSession.getAccessToken(),
  refreshAccessToken: () => authSession.refreshAccessToken(),
  onAuthFailure: () => {
    authSession.clearSession();
  },
});

interface AuthProviderProps {
  children: ReactNode;
}

export function AuthProvider({ children }: AuthProviderProps) {
  const queryClient = useQueryClient();
  const [snapshot, setSnapshot] = useState<AuthSnapshot>(() => authSession.getSnapshot());

  useEffect(() => {
    setSnapshot(authSession.getSnapshot());
    const unsubscribe = authSession.subscribe(setSnapshot);
    const unsubscribeClear = authSession.onSessionCleared(() => {
      queryClient.removeQueries({ queryKey: ['collections'] });
    });

    void authSession.restoreSession();

    return () => {
      unsubscribe();
      unsubscribeClear();
    };
  }, [queryClient]);

  const login = useCallback(async (payload: LoginRequest): Promise<User> => {
    const response = await loginUser(payload);
    authSession.setSession(response.access_token, response.user);
    return response.user;
  }, []);

  const register = useCallback(async (payload: RegisterRequest): Promise<User> => {
    return registerUser(payload);
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    try {
      await logoutSession();
    } finally {
      authSession.clearSession();
    }
  }, []);

  const logoutAll = useCallback(async (): Promise<void> => {
    try {
      await logoutAllSessions();
    } finally {
      authSession.clearSession();
    }
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user: snapshot.user,
        accessToken: snapshot.accessToken,
        isAuthenticated: Boolean(snapshot.accessToken && snapshot.user),
        isRestoring: snapshot.isRestoring,
        login,
        register,
        logout,
        logoutAll,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}
