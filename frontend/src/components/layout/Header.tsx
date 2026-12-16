import { Menu } from 'lucide-react';

import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useReadinessHealth } from '@/hooks/useHealth';

interface HeaderProps {
  isSidebarOpen: boolean;
  onOpenSidebar: () => void;
}

export function Header({ isSidebarOpen, onOpenSidebar }: HeaderProps) {
  const health = useReadinessHealth();

  const badgeVariant =
    health.state === 'operational' ? 'success' : health.state === 'checking' ? 'warning' : 'danger';

  const dotClass =
    health.state === 'operational'
      ? 'bg-success'
      : health.state === 'checking'
        ? 'bg-warning animate-pulse'
        : 'bg-danger';

  return (
    <header className="sticky top-0 z-20 flex h-16 shrink-0 items-center justify-between border-b border-border bg-card px-3 sm:px-6">
      <div className="flex items-center gap-3">
        <Button
          variant="ghost"
          size="icon"
          onClick={onOpenSidebar}
          aria-label="Open navigation menu"
          aria-expanded={isSidebarOpen}
          aria-controls="primary-navigation"
          className="lg:hidden"
        >
          <Menu className="h-5 w-5" />
        </Button>
        <div className="hidden sm:block">
          <p className="text-sm font-semibold tracking-tight text-foreground">Research Workspace</p>
          <p className="text-xs text-muted-foreground">Grounded answers. Clear sources.</p>
        </div>
      </div>

      <div className="flex items-center gap-2.5">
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
      </div>
    </header>
  );
}
