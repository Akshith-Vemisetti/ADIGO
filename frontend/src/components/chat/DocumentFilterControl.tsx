import { CheckSquare, Filter, Square } from 'lucide-react';
import { useState } from 'react';

import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import type { DocumentItem } from '@/types/document';

interface DocumentFilterControlProps {
  completedDocuments: DocumentItem[];
  selectedDocumentIds: string[];
  disabled?: boolean;
  onUpdateSelection: (nextIds: string[]) => Promise<void> | void;
}

export function DocumentFilterControl({
  completedDocuments,
  selectedDocumentIds,
  disabled = false,
  onUpdateSelection,
}: DocumentFilterControlProps) {
  const [open, setOpen] = useState(false);
  const [draftIds, setDraftIds] = useState<string[]>(selectedDocumentIds);

  const openModal = () => {
    setDraftIds(selectedDocumentIds);
    setOpen(true);
  };

  const toggleDoc = (docId: string) => {
    setDraftIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  const activeCount = selectedDocumentIds.length;
  const label =
    activeCount === 0
      ? `All completed docs (${String(completedDocuments.length)})`
      : `${String(activeCount)} of ${String(completedDocuments.length)} selected`;

  return (
    <>
      <div className="min-w-0" role="group" aria-labelledby="document-filter-label">
        <span id="document-filter-label" className="sr-only">
          Documents
        </span>
        <Button
          variant="outline"
          size="sm"
          className={`h-10 w-fit max-w-full min-w-0 justify-start gap-2 px-3 ${
            activeCount > 0
              ? 'border-primary/40 bg-accent text-accent-foreground hover:bg-accent/80'
              : ''
          }`}
          disabled={disabled || completedDocuments.length === 0}
          aria-label={`Filter source documents, ${label}`}
          title={label}
          onClick={openModal}
          data-testid="document-filter-button"
        >
          {activeCount > 0 ? (
            <CheckSquare aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
          ) : (
            <Filter aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
          )}
          <span className="min-w-0 truncate">{label}</span>
        </Button>
      </div>

      <Dialog
        open={open}
        onClose={() => {
          setOpen(false);
        }}
        title="Filter Search Documents"
        description="Choose specific completed documents or search across the entire collection."
      >
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-xs text-muted-foreground">
              {draftIds.length === 0
                ? 'Searching all completed documents'
                : `${String(draftIds.length)} of ${String(completedDocuments.length)} selected`}
            </span>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                setDraftIds([]);
              }}
            >
              Use all completed
            </Button>
          </div>

          <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
            {completedDocuments.map((doc) => {
              const checked = draftIds.includes(doc.id);
              return (
                <button
                  key={doc.id}
                  type="button"
                  aria-pressed={checked}
                  onClick={() => {
                    toggleDoc(doc.id);
                  }}
                  data-testid={`filter-doc-option-${doc.id}`}
                  className="flex w-full items-center justify-between rounded-lg border border-border bg-background px-3 py-2 text-left text-sm transition-colors hover:bg-accent cursor-pointer"
                >
                  <span className="flex min-w-0 items-center gap-2.5">
                    {checked ? (
                      <CheckSquare className="h-4 w-4 shrink-0 text-primary" />
                    ) : (
                      <Square className="h-4 w-4 shrink-0 text-muted-foreground" />
                    )}
                    <span className="truncate font-medium text-foreground">
                      {doc.original_filename}
                    </span>
                  </span>
                  <span className="ml-2 shrink-0 text-xs text-muted-foreground">
                    {doc.chunk_count} chunks
                  </span>
                </button>
              );
            })}
          </div>

          <div className="flex justify-end gap-2 border-t border-border pt-3">
            <Button
              variant="outline"
              onClick={() => {
                setOpen(false);
              }}
            >
              Cancel
            </Button>
            <Button
              data-testid="save-document-filter-button"
              onClick={() => {
                void onUpdateSelection(draftIds);
                setOpen(false);
              }}
            >
              Apply filter
            </Button>
          </div>
        </div>
      </Dialog>
    </>
  );
}
