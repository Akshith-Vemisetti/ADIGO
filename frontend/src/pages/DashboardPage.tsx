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
  Sparkles,
  Trash2,
} from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { CreateEditCollectionDialog } from '@/components/collections/CreateEditCollectionDialog';
import { DeleteCollectionDialog } from '@/components/collections/DeleteCollectionDialog';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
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

export function DashboardPage() {
  const { user } = useAuth();
  const health = useReadinessHealth();

  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState<CollectionSortField>('updated_at');

  const [createOpen, setCreateOpen] = useState(false);
  const [editingCollection, setEditingCollection] = useState<Collection | null>(null);
  const [deletingCollection, setDeletingCollection] = useState<Collection | null>(null);

  const collectionsQuery = useCollectionsQuery({
    page,
    pageSize: 9,
    search,
    sortBy,
  });
  const recentConversationsQuery = useRecentConversationsQuery(6);
  const recentConversations = recentConversationsQuery.data?.items ?? [];

  const collections = collectionsQuery.data?.items ?? [];
  const pagination = collectionsQuery.data?.pagination;

  const collectionsErrorMessage =
    collectionsQuery.error instanceof ApiError
      ? collectionsQuery.error.message
      : collectionsQuery.error
        ? 'Failed to load knowledge collections.'
        : null;

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <section className="rounded-2xl border border-border bg-card p-6 shadow-xs sm:p-8">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full border border-border bg-muted/60 px-3 py-1 text-xs font-medium text-muted-foreground">
              <Sparkles className="h-3.5 w-3.5 text-primary" />
              <span>ADIGO Research Workspace</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              Welcome back{user ? `, ${user.full_name}` : ''}
            </h1>
            <p className="max-w-2xl text-sm text-muted-foreground sm:text-base">
              Organize your research documents into isolated knowledge collections before indexing
              and grounded retrieval.
            </p>
          </div>

          <div className="shrink-0 rounded-xl border border-border bg-background p-4">
            <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
              Backend Connectivity
            </p>
            <p className="mt-1 text-sm font-semibold text-foreground">{health.label}</p>
            {health.data ? (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {Object.entries(health.data.services).map(([name, state]) => (
                  <Badge key={name} variant={state === 'connected' ? 'success' : 'danger'}>
                    {name}: {state}
                  </Badge>
                ))}
              </div>
            ) : null}
          </div>
        </div>
      </section>

      <section id="collections" className="space-y-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="flex items-center gap-2 text-lg font-semibold text-foreground">
              <FolderKanban className="h-5 w-5 text-primary" />
              Knowledge Collections
            </h2>
            <p className="text-sm text-muted-foreground">
              Private workspaces scoped exclusively to your account.
            </p>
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
            <label htmlFor="collection-sort" className="text-xs font-medium text-muted-foreground">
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

        {collectionsQuery.isPending ? (
          <div
            className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
            data-testid="collections-loading"
          >
            {[1, 2, 3].map((item) => (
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
              <p className="text-sm font-medium text-rose-600 dark:text-rose-400" role="alert">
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
                {search.trim() ? 'No matching collections found' : 'No knowledge collections yet'}
              </p>
              <p className="mt-1 max-w-sm text-sm text-muted-foreground">
                {search.trim()
                  ? 'Try adjusting your search filter or create a new collection.'
                  : 'Create your first knowledge collection to prepare a workspace for your research documents.'}
              </p>
              {!search.trim() ? (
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
        ) : (
          <>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {collections.map((collection) => (
                <Card key={collection.id} className="flex flex-col justify-between">
                  <CardHeader>
                    <div className="flex items-start justify-between gap-2">
                      <CardTitle className="line-clamp-1 text-base">{collection.name}</CardTitle>
                      <Badge variant="secondary" className="shrink-0">
                        <FileText className="h-3 w-3" />
                        {collection.document_count}{' '}
                        {collection.document_count === 1 ? 'doc' : 'docs'}
                      </Badge>
                    </div>
                    <CardDescription className="line-clamp-2 min-h-10">
                      {collection.description ?? 'No description provided.'}
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <p className="text-xs text-muted-foreground">
                      Updated {formatDate(collection.updated_at)}
                    </p>
                    <div className="flex items-center justify-between gap-2 border-t border-border pt-3">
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
                          className="text-rose-600 hover:bg-rose-500/10 hover:text-rose-700 dark:text-rose-400"
                        >
                          <Trash2 className="h-4 w-4" />
                        </Button>
                      </div>
                    </div>
                  </CardContent>
                </Card>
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
        )}
      </section>

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <CardTitle className="flex items-center gap-2">
              <MessageSquareText className="h-4 w-4 text-primary" />
              Recent Conversations
            </CardTitle>
          </div>
          <CardDescription>
            Grounded multi-turn research threads with source citations.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {recentConversationsQuery.isPending ? (
            <div className="space-y-2">
              <div className="h-12 animate-pulse rounded-lg bg-muted" />
              <div className="h-12 animate-pulse rounded-lg bg-muted" />
            </div>
          ) : recentConversations.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border bg-muted/30 px-6 py-8 text-center">
              <MessageSquareText className="h-7 w-7 text-muted-foreground/60" />
              <p className="mt-2.5 text-sm font-medium text-foreground">No conversations yet</p>
              <p className="mt-1 max-w-xs text-xs text-muted-foreground">
                Open any collection with completed documents to start grounded research chat.
              </p>
            </div>
          ) : (
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
              {recentConversations.map((conv) => (
                <Link
                  key={conv.id}
                  to={`/collections/${conv.collection_id}/chat/${conv.id}`}
                  className="flex items-center justify-between rounded-xl border border-border bg-background p-3.5 transition-colors hover:border-primary/40 hover:bg-accent/40"
                >
                  <div className="min-w-0 pr-2">
                    <p className="truncate text-sm font-medium text-foreground">{conv.title}</p>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      {conv.provider === 'groq' ? 'Groq' : 'Gemini'} · {conv.message_count} msgs
                    </p>
                  </div>
                  <ArrowRight className="h-4 w-4 shrink-0 text-muted-foreground" />
                </Link>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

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
