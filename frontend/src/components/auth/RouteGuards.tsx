import { Loader2 } from 'lucide-react';
import { Navigate, Outlet, useLocation } from 'react-router-dom';

import { useAuth } from '@/hooks/useAuth';

interface RedirectState {
  from?: {
    pathname: string;
    search?: string;
  };
}

function SessionLoadingScreen() {
  return (
    <div
      className="flex min-h-screen flex-col items-center justify-center bg-background px-4 text-foreground"
      role="status"
      aria-live="polite"
      data-testid="session-loading"
    >
      <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-primary text-base font-bold text-primary-foreground shadow-sm">
        A
      </div>
      <div className="mt-4 flex items-center gap-2 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin text-primary" />
        <span>Restoring your ADIGO session...</span>
      </div>
    </div>
  );
}

export function ProtectedRoute() {
  const { isAuthenticated, isRestoring } = useAuth();
  const location = useLocation();

  if (isRestoring) {
    return <SessionLoadingScreen />;
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location }} />;
  }

  return <Outlet />;
}

export function PublicOnlyRoute() {
  const { isAuthenticated, isRestoring } = useAuth();
  const location = useLocation();

  if (isRestoring) {
    return <SessionLoadingScreen />;
  }

  if (isAuthenticated) {
    const state = location.state as RedirectState | null;
    const target = state?.from?.pathname ? `${state.from.pathname}${state.from.search ?? ''}` : '/';
    return <Navigate to={target} replace />;
  }

  return <Outlet />;
}
