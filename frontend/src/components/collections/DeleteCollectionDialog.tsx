import { AlertTriangle, Loader2 } from 'lucide-react';
import { useEffect } from 'react';

import { ApiError } from '@/api/client';
import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import { useDeleteCollectionMutation } from '@/hooks/useCollections';
import type { Collection } from '@/types/collection';

interface DeleteCollectionDialogProps {
  collection: Collection | null;
  onClose: () => void;
  onDeleted?: () => void;
}

export function DeleteCollectionDialog({
  collection,
  onClose,
  onDeleted,
}: DeleteCollectionDialogProps) {
  const deleteMutation = useDeleteCollectionMutation();

  useEffect(() => {
    if (collection) {
      deleteMutation.reset();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collection?.id]);

  const handleConfirmDelete = async () => {
    if (!collection || deleteMutation.isPending) {
      return;
    }
    await deleteMutation.mutateAsync(collection.id);
    onClose();
    onDeleted?.();
  };

  const errorMessage =
    deleteMutation.error instanceof ApiError
      ? deleteMutation.error.message
      : deleteMutation.error
        ? 'Failed to delete collection.'
        : null;

  return (
    <Dialog
      open={Boolean(collection)}
      onClose={onClose}
      title="Delete knowledge collection"
      description="This action permanently deletes the collection."
    >
      <div className="space-y-4">
        <div className="flex items-start gap-3 rounded-xl border border-danger/25 bg-danger/10 p-3.5 text-sm text-foreground">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-danger" />
          <p>
            Are you sure you want to delete{' '}
            <span className="font-semibold">{collection?.name}</span>?
          </p>
        </div>

        {errorMessage ? (
          <div
            role="alert"
            className="rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-sm text-danger"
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
              void handleConfirmDelete();
            }}
            disabled={deleteMutation.isPending}
            variant="destructive"
          >
            {deleteMutation.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
            Delete collection
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
