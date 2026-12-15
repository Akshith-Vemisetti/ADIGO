import { AlertTriangle, BookOpenCheck, FileText, Hash, X } from 'lucide-react';

import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import type { CitationItem } from '@/types/chat';

interface CitationPanelProps {
  citation: CitationItem | null;
  onClose: () => void;
}

export function CitationPanel({ citation, onClose }: CitationPanelProps) {
  if (!citation) {
    return null;
  }

  const isPdf = citation.file_type.toLowerCase() === 'pdf';

  return (
    <aside
      aria-label="Citation source inspector"
      data-testid="citation-source-panel"
      className="flex h-full w-full flex-col rounded-xl border border-border bg-card shadow-sm lg:w-80 xl:w-96"
    >
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <div className="flex items-center gap-2">
          <BookOpenCheck className="h-4 w-4 text-primary" />
          <span className="text-sm font-semibold text-foreground">
            Source [{citation.citation_id}]
          </span>
        </div>
        <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close citation panel">
          <X className="h-4 w-4" />
        </Button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        <div className="space-y-2">
          <div className="flex items-start gap-2">
            <FileText className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
            <div className="min-w-0">
              <p className="break-words text-sm font-semibold text-foreground">
                {citation.document_name}
              </p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                <Badge variant="secondary">{citation.file_type.toUpperCase()}</Badge>
                {isPdf && citation.page_number !== null ? (
                  <Badge variant="default" data-testid="citation-page-badge">
                    Page {citation.page_number}
                  </Badge>
                ) : null}
                {citation.section ? (
                  <Badge variant="secondary" data-testid="citation-section-badge">
                    <Hash className="h-3 w-3" />
                    {citation.section}
                  </Badge>
                ) : null}
              </div>
            </div>
          </div>
        </div>

        {citation.source_deleted ? (
          <div
            role="status"
            data-testid="citation-source-deleted"
            className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-300"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <p className="font-medium">Source document deleted</p>
              <p className="mt-0.5 opacity-90">
                The original document was removed from this collection, so its excerpt was scrubbed.
              </p>
            </div>
          </div>
        ) : null}

        <div className="space-y-1.5">
          <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Supporting Excerpt
          </p>
          <div
            data-testid="citation-excerpt"
            className="rounded-lg border border-border bg-muted/40 p-3 text-xs leading-relaxed whitespace-pre-wrap text-foreground"
          >
            {citation.excerpt}
          </div>
        </div>
      </div>
    </aside>
  );
}
