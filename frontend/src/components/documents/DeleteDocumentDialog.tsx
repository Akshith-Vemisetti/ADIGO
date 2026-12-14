import { AlertTriangle, Loader2 } from 'lucide-react';
import { useEffect } from 'react';

import { ApiError } from '@/api/client';
import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import { useDeleteDocumentMutation } from '@/hooks/useDocuments';
import type { DocumentItem } from '@/types/document';

interface DeleteDocumentDialogProps {
  collectionId: string;
  document: DocumentItem | null;
  onClose: () => void;
}

export function DeleteDocumentDialog({
  collectionId,
  document,
  onClose,
}: DeleteDocumentDialogProps) {
  const deleteMutation = useDeleteDocumentMutation(collectionId);

  useEffect(() => {
    if (document) {
      deleteMutation.reset();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [document?.id]);

  const handleConfirm = async () => {
    if (!document || deleteMutation.isPending) {
      return;
    }
    await deleteMutation.mutateAsync(document.id);
    onClose();
  };

  const errorMessage =
    deleteMutation.error instanceof ApiError
      ? deleteMutation.error.message
      : deleteMutation.error
        ? 'Failed to delete document.'
        : null;

  return (
    <Dialog
      open={Boolean(document)}
      onClose={onClose}
      title="Delete document"
      description="This permanently removes the file, its chunks, and its Qdrant vectors."
    >
      <div className="space-y-4">
        <div className="flex items-start gap-3 rounded-xl border border-rose-500/25 bg-rose-500/10 p-3.5 text-sm text-rose-800 dark:text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" />
          <p>
            Are you sure you want to delete{' '}
            <span className="font-semibold">{document?.original_filename}</span>?
          </p>
        </div>

        {errorMessage ? (
          <div
            role="alert"
            className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-700 dark:text-rose-300"
          >
            {errorMessage}
          </div>
        ) : null}

        <div className="flex items-center justify-end gap-2 pt-1">
          <Button
            type="button"
            variant="outline"
            onClick={onClose}
            disabled={deleteMutation.isPending}
          >
            Cancel
          </Button>
          <Button
            type="button"
            onClick={() => {
              void handleConfirm();
            }}
            disabled={deleteMutation.isPending}
            className="bg-rose-600 text-white hover:bg-rose-700"
          >
            {deleteMutation.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
            Delete document
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
