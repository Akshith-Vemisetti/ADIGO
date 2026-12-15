import {
  AlertCircle,
  ArrowLeft,
  Calendar,
  ChevronLeft,
  ChevronRight,
  FileText,
  FolderOpen,
  Layers,
  Loader2,
  MessageSquareText,
  Pencil,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import { useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { CreateEditCollectionDialog } from '@/components/collections/CreateEditCollectionDialog';
import { DeleteCollectionDialog } from '@/components/collections/DeleteCollectionDialog';
import { DeleteDocumentDialog } from '@/components/documents/DeleteDocumentDialog';
import { DocumentUploadZone } from '@/components/documents/DocumentUploadZone';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { useCollectionDetailQuery } from '@/hooks/useCollections';
import { useCollectionDocumentsQuery, useReprocessDocumentMutation } from '@/hooks/useDocuments';
import type { DocumentItem, DocumentStatus } from '@/types/document';

function formatTimestamp(isoString: string): string {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) {
    return isoString;
  }
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${String(bytes)} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function statusBadgeProps(status: DocumentStatus): {
  label: string;
  variant: 'default' | 'secondary' | 'success' | 'warning' | 'danger';
  spinning: boolean;
} {
  switch (status) {
    case 'completed':
      return { label: 'Completed', variant: 'success', spinning: false };
    case 'failed':
      return { label: 'Failed', variant: 'danger', spinning: false };
    case 'processing':
      return { label: 'Processing', variant: 'warning', spinning: true };
    case 'queued':
      return { label: 'Queued', variant: 'warning', spinning: true };
    case 'deleting':
      return { label: 'Deleting', variant: 'secondary', spinning: true };
    case 'uploaded':
    default:
      return { label: 'Uploaded', variant: 'secondary', spinning: false };
  }
}

export function CollectionDetailPage() {
  const { collectionId = '' } = useParams();
  const navigate = useNavigate();
  const query = useCollectionDetailQuery(collectionId);

  const [docPage, setDocPage] = useState(1);
  const [statusFilter, setStatusFilter] = useState<DocumentStatus | ''>('');
  const [editOpen, setEditOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deletingDoc, setDeletingDoc] = useState<DocumentItem | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const documentsQuery = useCollectionDocumentsQuery(collectionId, {
    page: docPage,
    pageSize: 10,
    status: statusFilter || undefined,
    sortBy: 'created_at',
  });
  const reprocessMutation = useReprocessDocumentMutation(collectionId);

  if (query.isPending) {
    return (
      <div className="mx-auto max-w-5xl space-y-6" data-testid="collection-detail-loading">
        <div className="h-8 w-40 animate-pulse rounded bg-muted" />
        <Card className="animate-pulse">
          <CardHeader>
            <div className="h-7 w-1/2 rounded bg-muted" />
            <div className="mt-2 h-4 w-3/4 rounded bg-muted" />
          </CardHeader>
          <CardContent>
            <div className="h-32 rounded-xl bg-muted" />
          </CardContent>
        </Card>
      </div>
    );
  }

  if (query.isError) {
    const message =
      query.error instanceof ApiError
        ? query.error.message
        : 'Knowledge collection could not be loaded.';

    return (
      <div className="mx-auto max-w-5xl space-y-6">
        <Link to="/">
          <Button variant="ghost" size="sm">
            <ArrowLeft className="h-4 w-4" />
            Back to Dashboard
          </Button>
        </Link>
        <Card>
          <CardContent className="flex flex-col items-center justify-center py-12 text-center">
            <p className="text-base font-semibold text-foreground" role="alert">
              {message}
            </p>
            <Link to="/" className="mt-4">
              <Button variant="outline">Return to collections</Button>
            </Link>
          </CardContent>
        </Card>
      </div>
    );
  }

  const collection = query.data;
  const documents = documentsQuery.data?.items ?? [];
  const docPagination = documentsQuery.data?.pagination;

  const handleReprocess = async (docId: string) => {
    setActionError(null);
    try {
      await reprocessMutation.mutateAsync(docId);
    } catch (error) {
      if (error instanceof ApiError) {
        setActionError(error.message);
      } else {
        setActionError('Unable to reprocess document right now.');
      }
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <Link to="/">
          <Button variant="ghost" size="sm">
            <ArrowLeft className="h-4 w-4" />
            Back to Dashboard
          </Button>
        </Link>
      </div>

      <Card>
        <CardHeader>
          <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <CardTitle className="text-2xl font-bold">{collection.name}</CardTitle>
                <Badge variant="secondary">
                  <FileText className="h-3 w-3" />
                  {collection.document_count}{' '}
                  {collection.document_count === 1 ? 'document' : 'documents'}
                </Badge>
              </div>
              <CardDescription className="text-sm">
                {collection.description ?? 'No description provided for this collection.'}
              </CardDescription>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <Link to={`/collections/${collection.id}/chat`}>
                <Button size="sm" data-testid="open-research-chat-button">
                  <MessageSquareText className="h-3.5 w-3.5" />
                  Open Chat
                </Button>
              </Link>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setEditOpen(true);
                }}
              >
                <Pencil className="h-3.5 w-3.5" />
                Edit
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setDeleteOpen(true);
                }}
                className="text-rose-600 hover:bg-rose-500/10 hover:text-rose-700 dark:text-rose-400"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Delete
              </Button>
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="flex flex-wrap gap-4 border-t border-border pt-4 text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-1.5">
              <Calendar className="h-3.5 w-3.5" />
              Created {formatTimestamp(collection.created_at)}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Calendar className="h-3.5 w-3.5" />
              Updated {formatTimestamp(collection.updated_at)}
            </span>
          </div>

          <DocumentUploadZone collectionId={collection.id} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle className="text-lg">Documents</CardTitle>
              <CardDescription>
                Live ingestion progress, metadata, and chunk indexing status.
              </CardDescription>
            </div>

            <div className="flex items-center gap-2">
              <label htmlFor="doc-status-filter" className="text-xs text-muted-foreground">
                Status
              </label>
              <select
                id="doc-status-filter"
                value={statusFilter}
                onChange={(event) => {
                  setStatusFilter(event.target.value as DocumentStatus | '');
                  setDocPage(1);
                }}
                className="h-9 rounded-lg border border-border bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <option value="">All statuses</option>
                <option value="completed">Completed</option>
                <option value="processing">Processing</option>
                <option value="queued">Queued</option>
                <option value="failed">Failed</option>
              </select>
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {actionError ? (
            <div
              role="alert"
              className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-700 dark:text-rose-300"
            >
              {actionError}
            </div>
          ) : null}

          {documentsQuery.isPending ? (
            <div className="space-y-3" data-testid="documents-loading">
              {[1, 2].map((item) => (
                <div key={item} className="h-20 animate-pulse rounded-xl bg-muted" />
              ))}
            </div>
          ) : documentsQuery.isError ? (
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-center">
              <p className="text-sm text-rose-700 dark:text-rose-300" role="alert">
                {documentsQuery.error instanceof ApiError
                  ? documentsQuery.error.message
                  : 'Failed to load documents.'}
              </p>
              <Button
                variant="outline"
                size="sm"
                className="mt-3"
                onClick={() => {
                  void documentsQuery.refetch();
                }}
              >
                Retry
              </Button>
            </div>
          ) : documents.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border bg-muted/30 px-6 py-12 text-center">
              <FolderOpen className="h-10 w-10 text-muted-foreground/60" />
              <h2 className="mt-3 text-base font-semibold text-foreground">
                {statusFilter ? 'No matching documents' : 'No documents uploaded yet'}
              </h2>
              <p className="mt-1 max-w-md text-sm text-muted-foreground">
                {statusFilter
                  ? 'Try clearing the status filter to see all documents in this collection.'
                  : 'Upload PDF, DOCX, TXT, or Markdown files above to parse, chunk, and index them locally.'}
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {documents.map((doc) => {
                const badge = statusBadgeProps(doc.status);
                const isBusy =
                  doc.status === 'queued' ||
                  doc.status === 'processing' ||
                  doc.status === 'deleting';

                return (
                  <div
                    key={doc.id}
                    className="rounded-xl border border-border bg-background p-4 transition-colors"
                    data-testid={`document-row-${doc.id}`}
                  >
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                      <div className="min-w-0 space-y-1.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <FileText className="h-4 w-4 shrink-0 text-primary" />
                          <span className="truncate font-medium text-foreground">
                            {doc.original_filename}
                          </span>
                          <Badge variant="secondary">
                            {doc.file_extension.replace('.', '').toUpperCase()}
                          </Badge>
                          <Badge variant={badge.variant}>
                            {badge.spinning ? <Loader2 className="h-3 w-3 animate-spin" /> : null}
                            {badge.label}
                          </Badge>
                        </div>

                        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
                          <span>{formatBytes(doc.file_size_bytes)}</span>
                          {doc.page_count !== null ? (
                            <span>
                              {doc.page_count} {doc.page_count === 1 ? 'page' : 'pages'}
                            </span>
                          ) : null}
                          <span className="inline-flex items-center gap-1">
                            <Layers className="h-3 w-3" />
                            {doc.chunk_count} {doc.chunk_count === 1 ? 'chunk' : 'chunks'}
                          </span>
                          <span>Uploaded {formatTimestamp(doc.created_at)}</span>
                        </div>

                        {doc.status === 'failed' && doc.error_message ? (
                          <div
                            role="alert"
                            className="mt-2 flex items-start gap-2 rounded-lg border border-rose-500/25 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-300"
                          >
                            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                            <span>
                              {doc.error_code ? <strong>{doc.error_code}: </strong> : null}
                              {doc.error_message}
                            </span>
                          </div>
                        ) : null}
                      </div>

                      <div className="flex shrink-0 items-center gap-2">
                        <Button
                          variant="outline"
                          size="sm"
                          disabled={isBusy || reprocessMutation.isPending}
                          onClick={() => {
                            void handleReprocess(doc.id);
                          }}
                          aria-label={`Reprocess ${doc.original_filename}`}
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                          Reprocess
                        </Button>
                        <Button
                          variant="ghost"
                          size="icon"
                          disabled={doc.status === 'deleting'}
                          onClick={() => {
                            setDeletingDoc(doc);
                          }}
                          aria-label={`Delete ${doc.original_filename}`}
                          className="text-rose-600 hover:bg-rose-500/10 hover:text-rose-700 dark:text-rose-400"
                        >
                          <Trash2 className="h-4 w-4" />
                        </Button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {docPagination && docPagination.total_pages > 1 ? (
            <div className="flex items-center justify-between border-t border-border pt-4">
              <p className="text-xs text-muted-foreground">
                Page {docPagination.page} of {docPagination.total_pages} ({docPagination.total}{' '}
                documents)
              </p>
              <div className="flex items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!docPagination.has_prev}
                  onClick={() => {
                    setDocPage((prev) => Math.max(1, prev - 1));
                  }}
                >
                  <ChevronLeft className="h-4 w-4" />
                  Previous
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!docPagination.has_next}
                  onClick={() => {
                    setDocPage((prev) => prev + 1);
                  }}
                >
                  Next
                  <ChevronRight className="h-4 w-4" />
                </Button>
              </div>
            </div>
          ) : null}
        </CardContent>
      </Card>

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

      <DeleteDocumentDialog
        collectionId={collection.id}
        document={deletingDoc}
        onClose={() => {
          setDeletingDoc(null);
        }}
      />
    </div>
  );
}
