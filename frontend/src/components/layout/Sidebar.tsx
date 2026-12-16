import {
  ArrowUpRight,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  FileText,
  FolderKanban,
  LayoutDashboard,
  LogOut,
  MessageSquareText,
  Moon,
  Sun,
  User as UserIcon,
  X,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link, matchPath, useLocation, useNavigate } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { ConversationHistory } from '@/components/chat/ConversationSidebar';
import { Button } from '@/components/ui/button';
import { useAuth } from '@/hooks/useAuth';
import {
  useCollectionConversationsQuery,
  useCreateConversationMutation,
  useDeleteConversationMutation,
  useLlmModelsQuery,
  useUpdateConversationMutation,
} from '@/hooks/useChat';
import { useCollectionDetailQuery, useCollectionsQuery } from '@/hooks/useCollections';
import { useTheme } from '@/hooks/useTheme';
import { cn } from '@/lib/utils';

interface SidebarProps {
  isOpen: boolean;
  isCollapsed: boolean;
  onClose: () => void;
  onToggleCollapsed: () => void;
}

function getErrorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiError ? error.message : fallback;
}

export function Sidebar({ isOpen, isCollapsed, onClose, onToggleCollapsed }: SidebarProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const [isLoggingOut, setIsLoggingOut] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const collectionMatch = matchPath(
    { path: '/collections/:collectionId', end: false },
    location.pathname,
  );
  const collectionId = collectionMatch?.params.collectionId ?? '';
  const collectionPath = collectionMatch?.pathname ?? '';
  const conversationId = matchPath(
    '/collections/:collectionId/chat/:conversationId',
    location.pathname,
  )?.params.conversationId;
  const isChatRoute = Boolean(
    collectionId && location.pathname.startsWith(`${collectionPath}/chat`),
  );

  const dashboardActive = location.pathname === '/' && location.hash !== '#collections';
  const collectionsActive =
    (location.pathname === '/' && location.hash === '#collections') || Boolean(collectionMatch);

  const collectionsQuery = useCollectionsQuery({ page: 1, pageSize: 5, sortBy: 'updated_at' });
  const collectionQuery = useCollectionDetailQuery(collectionId);
  const conversationsQuery = useCollectionConversationsQuery(collectionId);
  const modelsQuery = useLlmModelsQuery(Boolean(collectionId));
  const createConversationMutation = useCreateConversationMutation(collectionId);
  const updateConversationMutation = useUpdateConversationMutation(collectionId);
  const deleteConversationMutation = useDeleteConversationMutation(collectionId);

  const collections = collectionsQuery.data?.items.slice(0, 5) ?? [];
  const conversations = conversationsQuery.data?.items ?? [];
  const hasMoreCollections = (collectionsQuery.data?.pagination.total ?? 0) > 5;

  useEffect(() => {
    if (!isOpen) {
      return;
    }

    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const focusableSelector =
      'a[href], button:not(:disabled):not([tabindex="-1"]), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), summary, [tabindex]:not([tabindex="-1"])';
    const navigation = document.getElementById('primary-navigation');
    const focusable = () =>
      navigation ? Array.from(navigation.querySelectorAll<HTMLElement>(focusableSelector)) : [];
    focusable()[0]?.focus();

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
        return;
      }

      if (event.key !== 'Tab') {
        return;
      }

      const items = focusable();
      if (items.length === 0) {
        return;
      }

      const first = items[0];
      const last = items[items.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      if (previousFocus?.isConnected) {
        previousFocus.focus();
      }
    };
  }, [isOpen, onClose]);

  const handleLogout = async () => {
    setIsLoggingOut(true);
    try {
      await logout();
    } finally {
      setIsLoggingOut(false);
    }
  };

  const handleCreateConversation = async () => {
    setCreateError(null);
    const models = modelsQuery.data ?? [];
    const defaultModel = models.find((model) => model.is_default) ?? models.at(0);

    try {
      const created = await createConversationMutation.mutateAsync({
        provider: defaultModel?.provider ?? 'groq',
        model: defaultModel?.model ?? 'openai/gpt-oss-120b',
        selected_document_ids: [],
      });
      await navigate(`/collections/${collectionId}/chat/${created.id}`);
      onClose();
    } catch (error) {
      setCreateError(getErrorMessage(error, 'Unable to start a conversation right now.'));
    }
  };

  const handleDeleteConversation = async (targetId: string) => {
    await deleteConversationMutation.mutateAsync(targetId);
    if (targetId === conversationId) {
      const remaining = conversations.filter((conversation) => conversation.id !== targetId);
      await navigate(
        remaining.length > 0
          ? `/collections/${collectionId}/chat/${remaining[0].id}`
          : `/collections/${collectionId}/chat`,
        { replace: true },
      );
    }
  };

  const closeAfterNavigation = () => {
    onClose();
  };

  const linkClass = (active: boolean) =>
    cn(
      'flex min-h-10 items-center gap-3 rounded-lg px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none',
      isCollapsed && 'lg:justify-center lg:px-0',
      active
        ? 'bg-accent text-accent-foreground'
        : 'text-muted-foreground hover:bg-accent/70 hover:text-foreground',
    );

  return (
    <>
      {isOpen ? (
        <button
          type="button"
          aria-label="Close navigation drawer"
          tabIndex={-1}
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={onClose}
        />
      ) : null}

      <aside
        id="primary-navigation"
        aria-label="Primary navigation"
        role={isOpen ? 'dialog' : undefined}
        aria-modal={isOpen ? true : undefined}
        className={cn(
          'fixed inset-y-0 left-0 z-40 flex w-[min(18rem,calc(100vw-2rem))] flex-col border-r border-border bg-card transition-[width,transform] duration-200 lg:static lg:translate-x-0 motion-reduce:transition-none',
          isCollapsed ? 'lg:w-16' : 'lg:w-60',
          isOpen ? 'translate-x-0' : '-translate-x-full',
        )}
        data-mobile-closed={!isOpen}
      >
        <div
          className={cn(
            'flex h-16 shrink-0 items-center justify-between border-b border-border px-4',
            isCollapsed && 'lg:justify-center lg:gap-0 lg:px-0',
          )}
        >
          <Link
            to="/"
            onClick={closeAfterNavigation}
            aria-label="ADIGO Dashboard"
            title="ADIGO"
            className={cn(
              'flex min-w-0 items-center gap-2.5 rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
              isCollapsed && 'lg:h-7 lg:w-7 lg:justify-center',
            )}
          >
            <span
              className={cn(
                'flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-primary text-sm font-bold tracking-tight text-primary-foreground',
                isCollapsed && 'lg:h-7 lg:w-7',
              )}
            >
              A
            </span>
            <span className={cn('min-w-0', isCollapsed && 'lg:sr-only')}>
              <span className="block text-base font-bold tracking-[0.12em] text-foreground">
                ADIGO
              </span>
              <span className="mt-0.5 block text-[11px] leading-none text-muted-foreground">
                Research workspace
              </span>
            </span>
          </Link>

          <Button
            type="button"
            variant="ghost"
            size="icon"
            className={cn('hidden shrink-0 lg:inline-flex', isCollapsed && 'lg:h-7 lg:w-7')}
            aria-label={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-expanded={!isCollapsed}
            onClick={onToggleCollapsed}
            title={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {isCollapsed ? (
              <ChevronRight className="h-4 w-4" />
            ) : (
              <ChevronLeft className="h-4 w-4" />
            )}
          </Button>

          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="shrink-0 lg:hidden"
            aria-label="Close navigation menu"
            onClick={onClose}
          >
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto overscroll-contain py-3">
          <nav aria-label="Workspace navigation" className="space-y-1 px-2">
            <Link
              to="/"
              onClick={closeAfterNavigation}
              aria-current={dashboardActive ? 'page' : undefined}
              aria-label="Dashboard"
              title="Dashboard"
              className={linkClass(dashboardActive)}
            >
              <LayoutDashboard aria-hidden="true" className="h-4 w-4 shrink-0" />
              <span className={cn('truncate', isCollapsed && 'lg:sr-only')}>Dashboard</span>
            </Link>
            <Link
              to="/#collections"
              onClick={closeAfterNavigation}
              aria-current={collectionsActive ? 'location' : undefined}
              aria-label="Collections"
              title="Collections"
              className={linkClass(collectionsActive)}
            >
              <BookOpen aria-hidden="true" className="h-4 w-4 shrink-0" />
              <span className={cn('truncate', isCollapsed && 'lg:sr-only')}>Collections</span>
            </Link>
          </nav>

          <section
            aria-label="Your collections"
            aria-busy={collectionsQuery.isPending}
            className="mt-5 px-2"
          >
            <h2
              className={cn(
                'px-3 pb-2 text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground',
                isCollapsed && 'lg:sr-only',
              )}
            >
              Your collections
            </h2>
            {collectionsQuery.isPending ? (
              <div className="space-y-2 px-2" aria-label="Loading collections">
                {[0, 1, 2].map((item) => (
                  <div
                    key={item}
                    className="h-9 animate-pulse rounded-md bg-muted motion-reduce:animate-none"
                  />
                ))}
              </div>
            ) : collectionsQuery.isError ? (
              <p
                role="alert"
                className={cn(
                  'px-3 py-2 text-xs leading-5 text-danger',
                  isCollapsed && 'lg:sr-only',
                )}
              >
                {getErrorMessage(collectionsQuery.error, 'Failed to load collections.')}
              </p>
            ) : collections.length === 0 ? (
              <p
                className={cn(
                  'px-3 py-2 text-xs leading-5 text-muted-foreground',
                  isCollapsed && 'lg:sr-only',
                )}
              >
                No collections yet.
              </p>
            ) : (
              <ul className="space-y-1">
                {collections.map((collection) => {
                  const isCurrent = collection.id === collectionId;
                  return (
                    <li key={collection.id}>
                      <Link
                        to={`/collections/${collection.id}`}
                        onClick={closeAfterNavigation}
                        aria-current={isCurrent ? 'location' : undefined}
                        aria-label={collection.name}
                        title={collection.name}
                        className={cn(
                          'flex min-h-9 min-w-0 items-center gap-3 rounded-lg px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
                          isCollapsed && 'lg:justify-center lg:px-0',
                          isCurrent
                            ? 'bg-accent text-accent-foreground'
                            : 'text-muted-foreground hover:bg-accent/70 hover:text-foreground',
                        )}
                      >
                        <FolderKanban aria-hidden="true" className="h-4 w-4 shrink-0" />
                        <span className={cn('truncate', isCollapsed && 'lg:sr-only')}>
                          {collection.name}
                        </span>
                      </Link>
                    </li>
                  );
                })}
              </ul>
            )}
            {hasMoreCollections ? (
              <Link
                to="/#collections"
                onClick={closeAfterNavigation}
                aria-label="View all collections"
                title="View all collections"
                className={cn(
                  'mt-1 flex min-h-9 items-center gap-3 rounded-lg px-3 text-xs font-medium text-primary hover:bg-accent/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
                  isCollapsed && 'lg:justify-center lg:px-0',
                )}
              >
                <ArrowUpRight aria-hidden="true" className="h-4 w-4 shrink-0" />
                <span className={cn('truncate', isCollapsed && 'lg:sr-only')}>
                  View all collections
                </span>
              </Link>
            ) : null}
          </section>

          {collectionId ? (
            <section aria-label="Current collection" className="mt-5 border-t border-border pt-4">
              <div className={cn('px-4 pb-2', isCollapsed && 'lg:sr-only')}>
                <h2
                  className="truncate text-sm font-semibold text-foreground"
                  title={collectionQuery.data?.name}
                >
                  {collectionQuery.isPending
                    ? 'Loading collection…'
                    : (collectionQuery.data?.name ?? 'Current collection')}
                </h2>
                {collectionQuery.isError ? (
                  <p role="alert" className="mt-1 text-xs text-danger">
                    {getErrorMessage(collectionQuery.error, 'Collection details unavailable.')}
                  </p>
                ) : null}
              </div>

              <nav aria-label="Collection navigation" className="space-y-1 px-2">
                <Link
                  to={`/collections/${collectionId}`}
                  onClick={closeAfterNavigation}
                  aria-current={!isChatRoute ? 'page' : undefined}
                  aria-label="Documents"
                  title="Documents"
                  className={linkClass(!isChatRoute)}
                >
                  <FileText aria-hidden="true" className="h-4 w-4 shrink-0" />
                  <span className={cn('truncate', isCollapsed && 'lg:sr-only')}>Documents</span>
                </Link>
                <Link
                  to={`/collections/${collectionId}/chat`}
                  onClick={closeAfterNavigation}
                  aria-current={isChatRoute ? (conversationId ? 'location' : 'page') : undefined}
                  aria-label="Conversations"
                  title="Conversations"
                  className={linkClass(isChatRoute)}
                >
                  <MessageSquareText aria-hidden="true" className="h-4 w-4 shrink-0" />
                  <span className={cn('truncate', isCollapsed && 'lg:sr-only')}>Conversations</span>
                </Link>
              </nav>

              {createError ? (
                <p role="alert" className="mx-4 mt-2 text-xs text-danger">
                  {createError}
                </p>
              ) : null}

              <ConversationHistory
                collectionId={collectionId}
                conversations={conversations}
                activeConversationId={conversationId}
                isLoading={conversationsQuery.isPending}
                isCreating={createConversationMutation.isPending}
                isCollapsed={isCollapsed}
                loadError={
                  conversationsQuery.isError
                    ? getErrorMessage(conversationsQuery.error, 'Failed to load conversations.')
                    : null
                }
                onCreateConversation={() => {
                  void handleCreateConversation();
                }}
                onRenameConversation={async (targetId, title) => {
                  await updateConversationMutation.mutateAsync({
                    conversationId: targetId,
                    payload: { title },
                  });
                }}
                onDeleteConversation={handleDeleteConversation}
              />
            </section>
          ) : null}
        </div>

        <footer className="shrink-0 space-y-3 border-t border-border p-3">
          {user ? (
            <div
              className={cn(
                'flex min-w-0 items-center gap-2.5 rounded-lg px-2 py-2',
                isCollapsed && 'lg:justify-center lg:px-0',
              )}
              aria-label={`Signed in as ${user.full_name}, ${user.email}`}
              title={`${user.full_name} · ${user.email}`}
            >
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-accent text-accent-foreground">
                <UserIcon aria-hidden="true" className="h-4 w-4" />
              </span>
              <span className={cn('min-w-0', isCollapsed && 'lg:sr-only')}>
                <span className="block truncate text-xs font-medium text-foreground">
                  {user.full_name}
                </span>
                <span className="block truncate text-[11px] text-muted-foreground">
                  {user.email}
                </span>
              </span>
            </div>
          ) : null}

          <div className="grid gap-1">
            <Button
              type="button"
              variant="ghost"
              size={isCollapsed ? 'icon' : 'sm'}
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              className={cn('justify-start', isCollapsed && 'lg:h-9 lg:w-9 lg:justify-center')}
            >
              {theme === 'dark' ? (
                <Sun aria-hidden="true" className="h-4 w-4" />
              ) : (
                <Moon aria-hidden="true" className="h-4 w-4" />
              )}
              <span className={cn(isCollapsed && 'lg:sr-only')}>
                {theme === 'dark' ? 'Light theme' : 'Dark theme'}
              </span>
            </Button>
            {user ? (
              <Button
                type="button"
                variant="ghost"
                size={isCollapsed ? 'icon' : 'sm'}
                onClick={() => {
                  void handleLogout();
                }}
                disabled={isLoggingOut}
                aria-label={isLoggingOut ? 'Signing out' : 'Sign out'}
                title="Sign out"
                className={cn(
                  'justify-start text-danger hover:bg-danger/10 hover:text-danger',
                  isCollapsed && 'lg:h-9 lg:w-9 lg:justify-center',
                )}
              >
                <LogOut aria-hidden="true" className="h-4 w-4" />
                <span className={cn(isCollapsed && 'lg:sr-only')}>
                  {isLoggingOut ? 'Signing out…' : 'Sign out'}
                </span>
              </Button>
            ) : null}
          </div>
        </footer>
      </aside>
    </>
  );
}
