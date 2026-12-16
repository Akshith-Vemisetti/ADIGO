import type { ReactNode } from 'react';
import { Outlet, useLocation } from 'react-router-dom';

import { HomeNavbar } from '@/components/layout/HomeNavbar';

interface AppShellProps {
  children?: ReactNode;
}

export function AppShell({ children }: AppShellProps) {
  const location = useLocation();
  const isCollectionsArea =
    location.pathname.startsWith('/collections/') ||
    (location.pathname === '/' && location.hash === '#collections');

  return (
    <div className="flex min-h-[100svh] flex-col bg-background text-foreground">
      <a
        href="#main-content"
        className="fixed top-3 left-3 z-[100] -translate-y-20 rounded-lg bg-card px-4 py-2 text-sm font-medium text-foreground shadow-lg transition-transform focus:translate-y-0"
      >
        Skip to content
      </a>
      <div className="flex min-w-0 flex-1 flex-col">
        <HomeNavbar activeSection={isCollectionsArea ? 'collections' : 'home'} />
        <main id="main-content" className="min-h-0 min-w-0 flex-1 p-3 sm:p-5 lg:p-7">
          {children ?? <Outlet />}
        </main>
      </div>
    </div>
  );
}
