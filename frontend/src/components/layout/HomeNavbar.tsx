import { ChevronDown, LogOut, Moon, Sun, UserRound } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';

import { Button } from '@/components/ui/button';
import { useAuth } from '@/hooks/useAuth';
import { useTheme } from '@/hooks/useTheme';
import { cn } from '@/lib/utils';

interface HomeNavbarProps {
  activeSection?: 'home' | 'collections';
}

export function HomeNavbar({ activeSection }: HomeNavbarProps) {
  const { user, logout } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const location = useLocation();
  const [accountOpen, setAccountOpen] = useState(false);
  const [isLoggingOut, setIsLoggingOut] = useState(false);
  const accountRef = useRef<HTMLDivElement | null>(null);
  const accountButtonRef = useRef<HTMLButtonElement | null>(null);

  const selectedSection =
    activeSection ?? (location.hash === '#collections' ? 'collections' : 'home');
  const isCollectionsPage = selectedSection === 'collections';
  const isCollectionsLibrary = location.pathname === '/' && location.hash === '#collections';

  useEffect(() => {
    if (!accountOpen) {
      return;
    }

    const handlePointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && !accountRef.current?.contains(event.target)) {
        setAccountOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setAccountOpen(false);
        accountButtonRef.current?.focus();
      }
    };

    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [accountOpen]);

  const handleLogout = async () => {
    setIsLoggingOut(true);
    try {
      await logout();
    } finally {
      setIsLoggingOut(false);
    }
  };

  const tabClass = (active: boolean) =>
    cn(
      'relative inline-flex min-h-10 items-center rounded-lg px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none',
      active
        ? 'bg-accent text-accent-foreground'
        : 'text-muted-foreground hover:bg-accent/70 hover:text-foreground',
    );

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/90">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-2 px-3 sm:px-5 lg:px-7">
        <div className="flex min-w-0 items-center gap-3 sm:gap-6">
          <div className="flex shrink-0 items-center gap-2">
            <span
              role="img"
              aria-label="ADIGO mark"
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-sm font-bold text-primary-foreground"
            >
              A
            </span>
            <span className="hidden text-sm font-bold tracking-[0.12em] text-foreground min-[380px]:inline">
              ADIGO
            </span>
          </div>

          <nav aria-label="Primary navigation" className="flex items-center gap-1">
            <Link
              to="/"
              onClick={() => {
                setAccountOpen(false);
              }}
              aria-current={selectedSection === 'home' ? 'page' : undefined}
              className={tabClass(!isCollectionsPage)}
            >
              Home
            </Link>
            <Link
              to="/#collections"
              onClick={() => {
                setAccountOpen(false);
              }}
              aria-current={
                isCollectionsPage ? (isCollectionsLibrary ? 'page' : 'location') : undefined
              }
              className={tabClass(isCollectionsPage)}
            >
              Collections
            </Link>
          </nav>
        </div>

        <div className="relative shrink-0" ref={accountRef}>
          <button
            ref={accountButtonRef}
            type="button"
            aria-label="Account menu"
            aria-expanded={accountOpen}
            aria-controls="home-account-menu"
            onClick={() => {
              setAccountOpen((open) => !open);
            }}
            className="inline-flex h-9 max-w-40 items-center justify-center gap-2 rounded-[var(--radius-control)] px-2 text-sm font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:max-w-56 sm:px-3 motion-reduce:transition-none"
          >
            <UserRound aria-hidden="true" className="h-4 w-4 shrink-0" />
            <span className="hidden truncate sm:inline">{user?.full_name ?? 'Account'}</span>
            <ChevronDown aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
          </button>

          {accountOpen ? (
            <div
              id="home-account-menu"
              role="group"
              aria-label="Account options"
              className="absolute right-0 top-[calc(100%+0.55rem)] z-40 w-[min(18rem,calc(100vw-1.5rem))] rounded-xl border border-border bg-card p-2 shadow-[var(--shadow-card)]"
            >
              <div
                className="border-b border-border px-3 py-2.5"
                aria-label={
                  user ? `Signed in as ${user.full_name}, ${user.email}` : 'Account identity'
                }
              >
                <p className="truncate text-sm font-medium text-foreground">
                  {user?.full_name ?? 'Account'}
                </p>
                {user ? (
                  <p className="truncate text-xs text-muted-foreground">{user.email}</p>
                ) : null}
              </div>
              <div className="grid gap-1 pt-2">
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="justify-start"
                  aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
                  onClick={toggleTheme}
                >
                  {theme === 'dark' ? (
                    <Sun aria-hidden="true" className="h-4 w-4" />
                  ) : (
                    <Moon aria-hidden="true" className="h-4 w-4" />
                  )}
                  {theme === 'dark' ? 'Light theme' : 'Dark theme'}
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="justify-start text-danger hover:bg-danger/10 hover:text-danger"
                  aria-label={isLoggingOut ? 'Signing out' : 'Sign out'}
                  disabled={isLoggingOut}
                  onClick={() => {
                    void handleLogout();
                  }}
                >
                  <LogOut aria-hidden="true" className="h-4 w-4" />
                  {isLoggingOut ? 'Signing out…' : 'Sign out'}
                </Button>
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </header>
  );
}
