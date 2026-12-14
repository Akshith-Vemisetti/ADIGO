import { zodResolver } from '@hookform/resolvers/zod';
import { Loader2 } from 'lucide-react';
import { useEffect } from 'react';
import { useForm } from 'react-hook-form';
import { z } from 'zod';

import { ApiError } from '@/api/client';
import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Textarea } from '@/components/ui/textarea';
import { useCreateCollectionMutation, useUpdateCollectionMutation } from '@/hooks/useCollections';
import type { Collection } from '@/types/collection';

const collectionSchema = z.object({
  name: z
    .string()
    .trim()
    .min(1, 'Collection name is required.')
    .max(120, 'Collection name must be 120 characters or fewer.'),
  description: z
    .string()
    .trim()
    .max(1000, 'Description must be 1000 characters or fewer.')
    .optional(),
});

type CollectionFormValues = z.infer<typeof collectionSchema>;

interface CreateEditCollectionDialogProps {
  open: boolean;
  onClose: () => void;
  collection?: Collection | null;
}

export function CreateEditCollectionDialog({
  open,
  onClose,
  collection = null,
}: CreateEditCollectionDialogProps) {
  const isEditing = Boolean(collection);
  const createMutation = useCreateCollectionMutation();
  const updateMutation = useUpdateCollectionMutation();
  const activeMutation = isEditing ? updateMutation : createMutation;

  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<CollectionFormValues>({
    resolver: zodResolver(collectionSchema),
    defaultValues: {
      name: collection?.name ?? '',
      description: collection?.description ?? '',
    },
  });

  useEffect(() => {
    if (open) {
      createMutation.reset();
      updateMutation.reset();
      reset({
        name: collection?.name ?? '',
        description: collection?.description ?? '',
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, collection?.id, reset]);

  const onSubmit = async (values: CollectionFormValues) => {
    const descriptionValue = values.description?.trim() ? values.description.trim() : null;
    if (collection) {
      await updateMutation.mutateAsync({
        collectionId: collection.id,
        payload: {
          name: values.name.trim(),
          description: descriptionValue,
        },
      });
    } else {
      await createMutation.mutateAsync({
        name: values.name.trim(),
        description: descriptionValue,
      });
    }
    onClose();
  };

  const serverError =
    activeMutation.error instanceof ApiError
      ? activeMutation.error.message
      : activeMutation.error
        ? 'Failed to save collection. Please try again.'
        : null;

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={isEditing ? 'Edit knowledge collection' : 'Create knowledge collection'}
      description={
        isEditing
          ? 'Update the name or description of this knowledge workspace.'
          : 'Organize related research documents into an isolated knowledge collection.'
      }
    >
      <form
        onSubmit={(event) => {
          void handleSubmit(onSubmit)(event);
        }}
        className="space-y-4"
        noValidate
      >
        {serverError ? (
          <div
            role="alert"
            className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-700 dark:text-rose-300"
          >
            {serverError}
          </div>
        ) : null}

        <div className="space-y-1.5">
          <Label htmlFor="collection-name">Name</Label>
          <Input
            id="collection-name"
            placeholder="e.g. Transformer Architectures"
            disabled={activeMutation.isPending}
            {...register('name')}
          />
          {errors.name ? (
            <p className="text-xs text-rose-600 dark:text-rose-400">{errors.name.message}</p>
          ) : null}
        </div>

        <div className="space-y-1.5">
          <Label htmlFor="collection-description">Description (optional)</Label>
          <Textarea
            id="collection-description"
            placeholder="Papers, design specs, and benchmarks for attention mechanisms..."
            disabled={activeMutation.isPending}
            {...register('description')}
          />
          {errors.description ? (
            <p className="text-xs text-rose-600 dark:text-rose-400">{errors.description.message}</p>
          ) : null}
        </div>

        <div className="flex items-center justify-end gap-2 pt-2">
          <Button
            type="button"
            variant="outline"
            onClick={onClose}
            disabled={activeMutation.isPending}
          >
            Cancel
          </Button>
          <Button type="submit" disabled={activeMutation.isPending}>
            {activeMutation.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
            {isEditing ? 'Save changes' : 'Create collection'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
