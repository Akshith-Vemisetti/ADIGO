import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  FileText,
  FolderKanban,
  MessageSquareText,
  Pencil,
  Plus,
  Search,
  Trash2,
} from 'lucide-react';
import { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { CreateEditCollectionDialog } from '@/components/collections/CreateEditCollectionDialog';
import { DeleteCollectionDialog } from '@/components/collections/DeleteCollectionDialog';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { useAuth } from '@/hooks/useAuth';
import { useRecentConversationsQuery } from '@/hooks/useChat';
import { useCollectionsQuery } from '@/hooks/useCollections';
import { useReadinessHealth } from '@/hooks/useHealth';
import type { Collection, CollectionSortField } from '@/types/collection';

function formatDate(isoString: string): string {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) {
    return isoString;
  }
  return date.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

function formatServiceName(name: string): string {
  if (name === 'mongodb') {
    return 'MongoDB';
  }
  return name.charAt(0).toUpperCase() + name.slice(1);
}

export function DashboardPage() {
  const { user } = useAuth();
  const health = useReadinessHealth();
  const location = useLocation();
  const isCollectionsPage = location.hash === '#collections';

  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState<CollectionSortField>('updated_at');

  const [createOpen, setCreateOpen] = useState(false);
  const [editingCollection, setEditingCollection] = useState<Collection | null>(null);
  const [deletingCollection, setDeletingCollection] = useState<Collection | null>(null);

  const collectionsQuery = useCollectionsQuery({
    page: isCollectionsPage ? page : 1,
    pageSize: isCollectionsPage ? 9 : 3,
    search: isCollectionsPage ? search : '',
    sortBy: isCollectionsPage ? sortBy : 'updated_at',
  });
  const recentConversationsQuery = useRecentConversationsQuery(5, !isCollectionsPage);
  const recentConversations = recentConversationsQuery.data?.items ?? [];

  const collections = collectionsQuery.data?.items ?? [];
  const pagination = collectionsQuery.data?.pagination;

  const collectionsErrorMessage =
    collectionsQuery.error instanceof ApiError
      ? collectionsQuery.error.message
      : collectionsQuery.error
        ? 'Failed to load knowledge collections.'
        : null;
  const isCollectionsLoading =
    collectionsQuery.isPending || (!isCollectionsPage && collectionsQuery.isPlaceholderData);
  const recentConversationsErrorMessage =
    recentConversationsQuery.error instanceof ApiError
      ? recentConversationsQuery.error.message
      : recentConversationsQuery.error
        ? 'Failed to load recent conversations.'
        : null;

  return (
    <div className="mx-auto w-full max-w-7xl space-y-8">
      {!isCollectionsPage ? (
        <section
          aria-labelledby="dashboard-welcome"
          className="flex flex-col gap-5 border-b border-border pb-6 sm:flex-row sm:items-end sm:justify-between"
        >
          <div className="min-w-0 space-y-2.5">
            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-primary">
              ADIGO · Document research
            </p>
            <h1 id="dashboard-welcome" className="break-words text-3xl tracking-tight sm:text-4xl">
              Welcome back{user ? `, ${user.full_name}` : ''}
            </h1>
            <p className="max-w-2xl text-sm leading-6 text-muted-foreground sm:text-base">
              Ask questions about your documents. Organize sources into collections and follow
              answers back to the evidence.
            </p>
          </div>

          <aside
            aria-label="System status and service connectivity"
            className="w-full shrink-0 border-t border-border pt-4 sm:w-auto sm:min-w-72 sm:border-l sm:border-t-0 sm:pl-5 sm:pt-0"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">
                System status
              </p>
              <Badge
                variant={
                  health.state === 'operational'
                    ? 'success'
                    : health.state === 'checking'
                      ? 'warning'
                      : 'danger'
                }
                role="status"
                aria-live="polite"
                data-testid="health-status-badge"
              >
                {health.label}
              </Badge>
            </div>
            {health.data ? (
              <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-2 text-xs text-muted-foreground">
                {Object.entries(health.data.services).map(([name, state]) => (
                  <li key={name} className="inline-flex items-center gap-1.5">
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        state === 'connected' ? 'bg-success' : 'bg-danger'
                      }`}
                      aria-hidden="true"
                    />
                    <span>
                      {formatServiceName(name)}: {state}
                    </span>
                  </li>
                ))}
              </ul>
            ) : null}
          </aside>
        </section>
      ) : (
        <section aria-labelledby="dashboard-welcome" className="border-b border-border pb-5">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-primary">
            ADIGO · Document research
          </p>
          <h1 id="dashboard-welcome" className="mt-2 text-3xl tracking-tight sm:text-4xl">
            Your collections
          </h1>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">
            Browse and manage your document workspaces.
          </p>
        </section>
      )}

      <section
        id="collections"
        aria-labelledby="collections-heading"
        className="scroll-mt-20 space-y-4"
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2">
            <h2
              id="collections-heading"
              className="flex items-center gap-2 text-lg font-semibold text-foreground"
            >
              <FolderKanban className="h-5 w-5 text-primary" />
              {isCollectionsPage ? 'Collections' : 'Recent collections'}
            </h2>
            {isCollectionsPage ? (
              <p className="w-full text-sm text-muted-foreground">
                Keep related documents together in focused workspaces.
              </p>
            ) : (
              <Link
                to="/#collections"
                className="inline-flex min-h-9 items-center gap-1 rounded-md text-sm font-medium text-primary underline-offset-4 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                View all collections
                <ArrowRight aria-hidden="true" className="h-3.5 w-3.5" />
              </Link>
            )}
          </div>

          <Button
            onClick={() => {
              setCreateOpen(true);
            }}
          >
            <Plus className="h-4 w-4" />
            New Collection
          </Button>
        </div>

        {isCollectionsPage ? (
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="relative w-full sm:max-w-xs">
              <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                type="search"
                placeholder="Search collections..."
                aria-label="Search collections"
                value={search}
                onChange={(event) => {
                  setSearch(event.target.value);
                  setPage(1);
                }}
                className="pl-9"
              />
            </div>

            <div className="flex items-center gap-2">
              <label
                htmlFor="collection-sort"
                className="text-xs font-medium text-muted-foreground"
              >
                Sort by
              </label>
              <select
                id="collection-sort"
                value={sortBy}
                onChange={(event) => {
                  setSortBy(event.target.value as CollectionSortField);
                  setPage(1);
                }}
                className="h-9 rounded-lg border border-border bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <option value="updated_at">Recently updated</option>
                <option value="created_at">Recently created</option>
                <option value="name">Name (A-Z)</option>
              </select>
            </div>
          </div>
        ) : null}

        {isCollectionsLoading ? (
          <div
            className={
              isCollectionsPage
                ? 'grid gap-4 sm:grid-cols-2 lg:grid-cols-3'
                : 'grid gap-4 sm:grid-cols-2 xl:grid-cols-3'
            }
            data-testid="collections-loading"
          >
            {Array.from({ length: isCollectionsPage ? 6 : 3 }, (_, index) => index).map((item) => (
              <Card key={item} className="animate-pulse">
                <CardHeader>
                  <div className="h-5 w-2/3 rounded bg-muted" />
                  <div className="mt-2 h-4 w-full rounded bg-muted" />
                </CardHeader>
                <CardContent>
                  <div className="h-8 w-1/2 rounded bg-muted" />
                </CardContent>
              </Card>
            ))}
          </div>
        ) : collectionsErrorMessage ? (
          <Card>
            <CardContent className="flex flex-col items-center justify-center py-10 text-center">
              <p className="text-sm font-medium text-danger" role="alert">
                {collectionsErrorMessage}
              </p>
              <Button
                variant="outline"
                size="sm"
                className="mt-4"
                onClick={() => {
                  void collectionsQuery.refetch();
                }}
              >
                Retry
              </Button>
            </CardContent>
          </Card>
        ) : collections.length === 0 ? (
          <Card>
            <CardContent className="flex flex-col items-center justify-center py-12 text-center">
              <FolderKanban className="h-10 w-10 text-muted-foreground/60" />
              <p className="mt-3 text-base font-medium text-foreground">
                {isCollectionsPage && search.trim()
                  ? 'No matching collections found'
                  : 'No knowledge collections yet'}
              </p>
              <p className="mt-1 max-w-sm text-sm text-muted-foreground">
                {isCollectionsPage && search.trim()
                  ? 'Try adjusting your search filter or create a new collection.'
                  : 'Create your first knowledge collection to prepare a workspace for your research documents.'}
              </p>
              {!(isCollectionsPage && search.trim()) ? (
                <Button
                  className="mt-5"
                  onClick={() => {
                    setCreateOpen(true);
                  }}
                >
                  <Plus className="h-4 w-4" />
                  Create your first collection
                </Button>
              ) : null}
            </CardContent>
          </Card>
        ) : isCollectionsPage ? (
          <>
            <div className="divide-y divide-border border-y border-border">
              {collections.map((collection) => (
                <article
                  key={collection.id}
                  className="grid gap-3 rounded-lg border border-border bg-card px-3 py-4 shadow-[var(--shadow-card)] sm:grid-cols-[minmax(0,1fr)_minmax(11rem,0.6fr)_auto] sm:items-center sm:rounded-none sm:border-0 sm:bg-transparent sm:px-4 sm:shadow-none"
                >
                  <div className="min-w-0">
                    <h3 className="truncate text-base text-foreground" title={collection.name}>
                      {collection.name}
                    </h3>
                    <p className="mt-1 line-clamp-2 text-sm text-muted-foreground">
                      {collection.description ?? 'No description provided.'}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
                    <span className="inline-flex items-center gap-1.5">
                      <FileText className="h-3.5 w-3.5" />
                      {collection.document_count}{' '}
                      {collection.document_count === 1 ? 'document' : 'documents'}
                    </span>
                    <span>Updated {formatDate(collection.updated_at)}</span>
                  </div>
                  <div className="flex items-center justify-between gap-2 border-t border-border pt-3 sm:justify-end sm:border-0 sm:pt-0">
                    <Link to={`/collections/${collection.id}`}>
                      <Button variant="secondary" size="sm">
                        Open
                        <ArrowRight className="h-3.5 w-3.5" />
                      </Button>
                    </Link>
                    <div className="flex items-center gap-1">
                      <Button
                        variant="ghost"
                        size="icon"
                        aria-label={`Edit ${collection.name}`}
                        onClick={() => {
                          setEditingCollection(collection);
                        }}
                      >
                        <Pencil className="h-4 w-4" />
                      </Button>
                      <Button
                        variant="ghost"
                        size="icon"
                        aria-label={`Delete ${collection.name}`}
                        onClick={() => {
                          setDeletingCollection(collection);
                        }}
                        className="text-danger hover:bg-danger/10"
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    </div>
                  </div>
                </article>
              ))}
            </div>

            {pagination && pagination.total_pages > 1 ? (
              <div className="flex items-center justify-between border-t border-border pt-4">
                <p className="text-xs text-muted-foreground">
                  Page {pagination.page} of {pagination.total_pages} ({pagination.total} total)
                </p>
                <div className="flex items-center gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={!pagination.has_prev}
                    onClick={() => {
                      setPage((prev) => Math.max(1, prev - 1));
                    }}
                  >
                    <ChevronLeft className="h-4 w-4" />
                    Previous
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={!pagination.has_next}
                    onClick={() => {
                      setPage((prev) => prev + 1);
                    }}
                  >
                    Next
                    <ChevronRight className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            ) : null}
          </>
        ) : (
          <div className="grid items-stretch gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {collections.slice(0, 3).map((collection) => (
              <article
                key={collection.id}
                className="flex min-w-0 flex-col overflow-hidden rounded-xl border border-border bg-card shadow-[var(--shadow-card)] transition-[border-color,transform,box-shadow] duration-150 hover:-translate-y-0.5 hover:border-primary/35 hover:shadow-md motion-reduce:transform-none motion-reduce:transition-none"
              >
                <Link
                  to={`/collections/${collection.id}`}
                  aria-label={`Open ${collection.name}`}
                  className="group flex min-w-0 flex-1 flex-col p-5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
                >
                  <div className="min-w-0">
                    <h3
                      className="break-words text-base font-semibold leading-6 text-foreground"
                      title={collection.name}
                    >
                      {collection.name}
                    </h3>
                    <p className="mt-2 break-words text-sm leading-5 text-muted-foreground">
                      {collection.description ?? 'No description provided.'}
                    </p>
                  </div>
                  <div className="mt-6 flex flex-wrap items-center gap-x-3 gap-y-2 border-t border-border pt-3 text-xs text-muted-foreground">
                    <span className="inline-flex items-center gap-1.5">
                      <FileText aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
                      {collection.document_count}{' '}
                      {collection.document_count === 1 ? 'document' : 'documents'}
                    </span>
                    <span className="break-words">Updated {formatDate(collection.updated_at)}</span>
                  </div>
                  <span className="mt-4 inline-flex items-center gap-1.5 text-sm font-medium text-primary">
                    Open collection
                    <ArrowRight
                      aria-hidden="true"
                      className="h-4 w-4 transition-transform group-hover:translate-x-0.5 motion-reduce:transition-none"
                    />
                  </span>
                </Link>
                <div className="flex items-center justify-end gap-1 border-t border-border px-3 py-2">
                  <Button
                    variant="ghost"
                    size="icon"
                    aria-label={`Edit ${collection.name}`}
                    onClick={() => {
                      setEditingCollection(collection);
                    }}
                  >
                    <Pencil aria-hidden="true" className="h-4 w-4" />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    aria-label={`Delete ${collection.name}`}
                    onClick={() => {
                      setDeletingCollection(collection);
                    }}
                    className="text-danger hover:bg-danger/10 hover:text-danger"
                  >
                    <Trash2 aria-hidden="true" className="h-4 w-4" />
                  </Button>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      {!isCollectionsPage ? (
        <section aria-labelledby="recent-conversations-heading" className="space-y-4">
          <div>
            <h2 id="recent-conversations-heading" className="flex items-center gap-2 text-xl">
              <MessageSquareText className="h-4 w-4 text-primary" />
              Recent conversations
            </h2>
            <p className="mt-1 text-sm text-muted-foreground">
              Continue where you left off across your collections.
            </p>
          </div>
          <div>
            {recentConversationsQuery.isPending ? (
              <div className="space-y-2" aria-label="Loading recent conversations">
                <div className="h-12 animate-pulse rounded-lg bg-muted" />
                <div className="h-12 animate-pulse rounded-lg bg-muted" />
              </div>
            ) : recentConversationsErrorMessage ? (
              <div className="rounded-lg border border-border px-4 py-5 text-center">
                <p className="text-sm font-medium text-danger" role="alert">
                  {recentConversationsErrorMessage}
                </p>
                <Button
                  variant="outline"
                  size="sm"
                  className="mt-3"
                  onClick={() => {
                    void recentConversationsQuery.refetch();
                  }}
                >
                  Retry
                </Button>
              </div>
            ) : recentConversations.length === 0 ? (
              <div className="rounded-lg border border-dashed border-border px-6 py-8 text-center">
                <MessageSquareText className="mx-auto h-7 w-7 text-muted-foreground/60" />
                <p className="mt-2.5 text-sm font-medium text-foreground">No conversations yet</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Open a collection with completed documents to start a conversation.
                </p>
              </div>
            ) : (
              <div className="divide-y divide-border border-y border-border">
                {recentConversations.map((conv) => (
                  <Link
                    key={conv.id}
                    to={`/collections/${conv.collection_id}/chat/${conv.id}`}
                    className="flex min-h-14 items-center justify-between gap-3 px-3 py-3 transition-colors hover:bg-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none sm:px-4"
                  >
                    <div className="min-w-0">
                      <p
                        className="truncate text-sm font-medium text-foreground"
                        title={conv.title}
                      >
                        {conv.title}
                      </p>
                      <p className="mt-0.5 text-xs text-muted-foreground">
                        {conv.provider === 'groq' ? 'Groq' : 'Gemini'} · {conv.message_count}{' '}
                        {conv.message_count === 1 ? 'message' : 'messages'}
                      </p>
                    </div>
                    <ArrowRight className="h-4 w-4 shrink-0 text-muted-foreground" />
                  </Link>
                ))}
              </div>
            )}
          </div>
        </section>
      ) : null}

      <CreateEditCollectionDialog
        open={createOpen}
        onClose={() => {
          setCreateOpen(false);
        }}
      />

      <CreateEditCollectionDialog
        open={Boolean(editingCollection)}
        collection={editingCollection}
        onClose={() => {
          setEditingCollection(null);
        }}
      />

      <DeleteCollectionDialog
        collection={deletingCollection}
        onClose={() => {
          setDeletingCollection(null);
        }}
      />
    </div>
  );
}
