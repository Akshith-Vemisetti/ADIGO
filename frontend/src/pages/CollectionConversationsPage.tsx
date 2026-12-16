import { AlertCircle, ChevronLeft, ChevronRight, Pencil, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { CollectionWorkspaceHeader } from '@/components/collections/CollectionWorkspaceHeader';
import { CreateEditCollectionDialog } from '@/components/collections/CreateEditCollectionDialog';
import { DeleteCollectionDialog } from '@/components/collections/DeleteCollectionDialog';
import { ConversationHistory } from '@/components/chat/ConversationSidebar';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import {
  useCollectionConversationsQuery,
  useCreateConversationMutation,
  useDeleteConversationMutation,
  useLlmModelsQuery,
  useUpdateConversationMutation,
} from '@/hooks/useChat';
import { useCollectionDetailQuery } from '@/hooks/useCollections';

const CONVERSATIONS_PER_PAGE = 50;

function getErrorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiError ? error.message : fallback;
}

export function CollectionConversationsPage() {
  const { collectionId = '' } = useParams();
  const navigate = useNavigate();
  const [page, setPage] = useState(1);
  const [editOpen, setEditOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const collectionQuery = useCollectionDetailQuery(collectionId);
  const conversationsQuery = useCollectionConversationsQuery(collectionId, {
    page,
    pageSize: CONVERSATIONS_PER_PAGE,
  });
  const modelsQuery = useLlmModelsQuery(false);
  const createConversationMutation = useCreateConversationMutation(collectionId);
  const updateConversationMutation = useUpdateConversationMutation(collectionId);
  const deleteConversationMutation = useDeleteConversationMutation(collectionId);

  const handleCreateConversation = async () => {
    setCreateError(null);
    try {
      let availableModels = modelsQuery.data;
      if (!availableModels) {
        const result = await modelsQuery.refetch();
        if (result.isError) {
          throw result.error;
        }
        availableModels = result.data ?? [];
      }
      const defaultModel =
        availableModels.find((model) => model.is_default) ?? availableModels.at(0);
      const created = await createConversationMutation.mutateAsync({
        provider: defaultModel?.provider ?? 'groq',
        model: defaultModel?.model ?? 'openai/gpt-oss-120b',
        selected_document_ids: [],
      });
      await navigate(`/collections/${collectionId}/chat/${created.id}`);
    } catch (error) {
      setCreateError(getErrorMessage(error, 'Unable to start a conversation right now.'));
    }
  };

  if (collectionQuery.isPending) {
    return (
      <div className="mx-auto max-w-6xl space-y-5" data-testid="collection-conversations-loading">
        <div className="h-5 w-40 animate-pulse rounded bg-muted motion-reduce:animate-none" />
        <div className="h-24 animate-pulse rounded-[var(--radius-card)] bg-muted motion-reduce:animate-none" />
        <div className="h-64 animate-pulse rounded-[var(--radius-card)] bg-muted motion-reduce:animate-none" />
      </div>
    );
  }

  if (collectionQuery.isError) {
    return (
      <div className="mx-auto max-w-5xl space-y-5">
        <Link
          to="/#collections"
          className="inline-flex min-h-10 items-center text-sm text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          Collections
        </Link>
        <Card>
          <CardContent className="flex flex-col items-center gap-3 py-12 text-center">
            <AlertCircle aria-hidden="true" className="h-8 w-8 text-danger" />
            <p className="text-sm font-medium text-foreground" role="alert">
              {getErrorMessage(collectionQuery.error, 'Knowledge collection could not be loaded.')}
            </p>
          </CardContent>
        </Card>
      </div>
    );
  }

  const collection = collectionQuery.data;
  const conversations = conversationsQuery.data?.items ?? [];
  const pagination = conversationsQuery.data?.pagination;

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <CollectionWorkspaceHeader
        collection={collection}
        activeTab="conversations"
        actions={
          <>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setEditOpen(true);
              }}
            >
              <Pencil aria-hidden="true" className="h-3.5 w-3.5" />
              Edit
            </Button>
            <Button
              variant="outline"
              size="sm"
              className="text-danger hover:bg-danger/10"
              onClick={() => {
                setDeleteOpen(true);
              }}
            >
              <Trash2 aria-hidden="true" className="h-3.5 w-3.5" />
              Delete
            </Button>
          </>
        }
      />

      <section
        aria-label="Collection conversations"
        className="rounded-[var(--radius-card)] border border-border bg-card p-3 shadow-[var(--shadow-card)] sm:p-5"
      >
        {createError ? (
          <p
            role="alert"
            className="mb-3 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-sm text-danger"
          >
            {createError}
          </p>
        ) : null}
        <ConversationHistory
          collectionId={collection.id}
          conversations={conversations}
          isLoading={conversationsQuery.isPending}
          isCreating={createConversationMutation.isPending || modelsQuery.isFetching}
          isCollapsed={false}
          loadError={
            conversationsQuery.isError
              ? getErrorMessage(conversationsQuery.error, 'Failed to load conversations.')
              : null
          }
          heading="Conversations"
          sectionLabel="Conversations"
          className="border-0 p-0"
          variant="page"
          onCreateConversation={() => {
            void handleCreateConversation();
          }}
          onRenameConversation={async (conversationId, title) => {
            await updateConversationMutation.mutateAsync({
              conversationId,
              payload: { title },
            });
          }}
          onDeleteConversation={async (conversationId) => {
            await deleteConversationMutation.mutateAsync(conversationId);
          }}
        />

        {pagination && pagination.total_pages > 1 ? (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
            <p className="text-xs text-muted-foreground">
              Page {pagination.page} of {pagination.total_pages} ({pagination.total} conversations)
            </p>
            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={!pagination.has_prev}
                onClick={() => {
                  setPage((current) => Math.max(1, current - 1));
                }}
              >
                <ChevronLeft aria-hidden="true" className="h-4 w-4" />
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={!pagination.has_next}
                onClick={() => {
                  setPage((current) => current + 1);
                }}
              >
                Next
                <ChevronRight aria-hidden="true" className="h-4 w-4" />
              </Button>
            </div>
          </div>
        ) : null}
      </section>

      <CreateEditCollectionDialog
        open={editOpen}
        collection={collection}
        onClose={() => {
          setEditOpen(false);
        }}
      />
      <DeleteCollectionDialog
        collection={deleteOpen ? collection : null}
        onClose={() => {
          setDeleteOpen(false);
        }}
        onDeleted={() => {
          void navigate('/', { replace: true });
        }}
      />
    </div>
  );
}
