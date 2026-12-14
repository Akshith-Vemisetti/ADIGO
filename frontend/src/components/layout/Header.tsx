import { LogOut, Menu, Moon, Sun, User as UserIcon } from 'lucide-react';
import { useState } from 'react';

import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useAuth } from '@/hooks/useAuth';
import { useReadinessHealth } from '@/hooks/useHealth';
import { useTheme } from '@/hooks/useTheme';

interface HeaderProps {
  onOpenSidebar: () => void;
}

export function Header({ onOpenSidebar }: HeaderProps) {
  const { theme, toggleTheme } = useTheme();
  const { user, logout } = useAuth();
  const health = useReadinessHealth();
  const [isLoggingOut, setIsLoggingOut] = useState(false);

  const badgeVariant =
    health.state === 'operational' ? 'success' : health.state === 'checking' ? 'warning' : 'danger';

  const dotClass =
    health.state === 'operational'
      ? 'bg-emerald-500'
      : health.state === 'checking'
        ? 'bg-amber-500 animate-pulse'
        : 'bg-rose-500';

  const handleLogout = async () => {
    setIsLoggingOut(true);
    try {
      await logout();
    } finally {
      setIsLoggingOut(false);
    }
  };

  return (
    <header className="flex h-16 shrink-0 items-center justify-between border-b border-border bg-card/80 px-4 backdrop-blur-xs sm:px-6">
      <div className="flex items-center gap-3">
        <Button
          variant="ghost"
          size="icon"
          onClick={onOpenSidebar}
          aria-label="Open navigation menu"
          className="lg:hidden"
        >
          <Menu className="h-5 w-5" />
        </Button>
        <div className="hidden sm:block">
          <p className="text-sm font-medium text-foreground">Research Workspace</p>
        </div>
      </div>

      <div className="flex items-center gap-2.5 sm:gap-3">
        <Badge
          variant={badgeVariant}
          role="status"
          aria-live="polite"
          data-testid="health-status-badge"
          className="hidden sm:inline-flex"
        >
          <span className={`h-2 w-2 rounded-full ${dotClass}`} aria-hidden="true" />
          <span>{health.label}</span>
        </Badge>

        {user ? (
          <div className="flex items-center gap-2 rounded-lg border border-border bg-background px-2.5 py-1.5 text-xs">
            <UserIcon className="h-3.5 w-3.5 text-muted-foreground" />
            <span className="max-w-32 truncate font-medium text-foreground" title={user.email}>
              {user.full_name}
            </span>
          </div>
        ) : null}

        <Button
          variant="outline"
          size="icon"
          onClick={toggleTheme}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </Button>

        {user ? (
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              void handleLogout();
            }}
            disabled={isLoggingOut}
            aria-label="Sign out"
          >
            <LogOut className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Sign out</span>
          </Button>
        ) : null}
      </div>
    </header>
  );
}
