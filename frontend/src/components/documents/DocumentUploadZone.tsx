import { AlertCircle, CheckCircle2, Loader2, UploadCloud, X } from 'lucide-react';
import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';

import { ApiError } from '@/api/client';
import { Button } from '@/components/ui/button';
import { useUploadDocumentsMutation } from '@/hooks/useDocuments';
import { cn } from '@/lib/utils';
import type { DocumentUploadResponse } from '@/types/document';

const MAX_FILES_PER_BATCH = 10;
const ACCEPTED_EXTENSIONS = '.pdf,.docx,.txt,.md';

interface DocumentUploadZoneProps {
  collectionId: string;
}

export function DocumentUploadZone({ collectionId }: DocumentUploadZoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const uploadMutation = useUploadDocumentsMutation(collectionId);

  const [isDragging, setIsDragging] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<DocumentUploadResponse | null>(null);

  const processFiles = async (selectedFiles: File[]) => {
    setClientError(null);
    setBatchResult(null);

    if (selectedFiles.length === 0) {
      return;
    }
    if (selectedFiles.length > MAX_FILES_PER_BATCH) {
      setClientError(`Please select at most ${String(MAX_FILES_PER_BATCH)} files per upload.`);
      return;
    }

    try {
      const response = await uploadMutation.mutateAsync(selectedFiles);
      setBatchResult(response);
    } catch (error) {
      if (error instanceof ApiError) {
        setClientError(error.message);
      } else {
        setClientError('Upload failed. Please verify your connection and try again.');
      }
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const fileList = event.target.files ? Array.from(event.target.files) : [];
    event.target.value = '';
    void processFiles(fileList);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (uploadMutation.isPending) {
      return;
    }
    const dropped = Array.from(event.dataTransfer.files);
    void processFiles(dropped);
  };

  return (
    <div className="space-y-3">
      <div
        onDragOver={(event) => {
          event.preventDefault();
          if (!uploadMutation.isPending) {
            setIsDragging(true);
          }
        }}
        onDragLeave={() => {
          setIsDragging(false);
        }}
        onDrop={handleDrop}
        className={cn(
          'flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors',
          isDragging
            ? 'border-primary bg-primary/5'
            : 'border-border bg-muted/30 hover:border-primary/50',
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS}
          multiple
          onChange={handleFileChange}
          className="sr-only"
          aria-label="Upload documents"
          data-testid="document-file-input"
        />

        {uploadMutation.isPending ? (
          <Loader2 className="h-9 w-9 animate-spin text-primary" />
        ) : (
          <UploadCloud className="h-9 w-9 text-primary" />
        )}

        <h3 className="mt-3 text-sm font-semibold text-foreground">
          {uploadMutation.isPending
            ? 'Uploading and queueing documents...'
            : 'Drag and drop documents here'}
        </h3>
        <p className="mt-1 max-w-md text-xs text-muted-foreground">
          Supports PDF, DOCX, TXT, and Markdown (.md) up to 25 MB each (max 10 files per batch).
        </p>

        <Button
          type="button"
          variant="outline"
          size="sm"
          className="mt-4"
          disabled={uploadMutation.isPending}
          onClick={() => {
            inputRef.current?.click();
          }}
        >
          Choose files
        </Button>
      </div>

      {clientError ? (
        <div
          role="alert"
          className="flex items-start justify-between gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-sm text-rose-700 dark:text-rose-300"
        >
          <span className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            {clientError}
          </span>
          <button
            type="button"
            onClick={() => {
              setClientError(null);
            }}
            aria-label="Dismiss upload error"
            className="rounded p-0.5 hover:bg-rose-500/20"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      ) : null}

      {batchResult ? (
        <div className="space-y-2" data-testid="upload-batch-summary">
          {batchResult.accepted.length > 0 ? (
            <div
              role="status"
              className="flex items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-sm text-emerald-700 dark:text-emerald-300"
            >
              <span className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                {batchResult.accepted.length}{' '}
                {batchResult.accepted.length === 1 ? 'document' : 'documents'} queued for ingestion.
              </span>
              <button
                type="button"
                onClick={() => {
                  setBatchResult(null);
                }}
                aria-label="Dismiss upload summary"
                className="rounded p-0.5 hover:bg-emerald-500/20"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          ) : null}

          {batchResult.rejected.length > 0 ? (
            <div
              role="alert"
              className="space-y-1.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-800 dark:text-amber-200"
            >
              <p className="font-semibold">
                {batchResult.rejected.length}{' '}
                {batchResult.rejected.length === 1 ? 'file was' : 'files were'} rejected:
              </p>
              <ul className="list-disc space-y-1 pl-4">
                {batchResult.rejected.map((item, idx) => (
                  <li key={`${item.filename}-${String(idx)}`}>
                    <span className="font-medium">{item.filename}</span>: {item.message} (
                    <code>{item.code}</code>)
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
