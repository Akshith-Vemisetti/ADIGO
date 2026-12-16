import { AlertTriangle, BookOpenCheck, FileText, Hash, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { Badge } from '@/components/ui/badge';
import type { CitationItem } from '@/types/chat';

interface CitationPanelProps {
  citation: CitationItem | null;
  onClose: () => void;
}

export function CitationPanel({ citation, onClose }: CitationPanelProps) {
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const onCloseRef = useRef(onClose);
  const [isWideScreen, setIsWideScreen] = useState(() => window.innerWidth >= 1440);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const handleResize = () => {
      setIsWideScreen(window.innerWidth >= 1440);
    };

    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
    };
  }, []);

  useEffect(() => {
    closeButtonRef.current?.focus();
  }, []);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== 'Tab' || isWideScreen) {
        return;
      }

      const panel = closeButtonRef.current?.closest('[data-testid="citation-source-panel"]');
      const focusable = panel?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      if (!focusable?.length) {
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [isWideScreen]);

  if (!citation) {
    return null;
  }

  const isPdf = citation.file_type.toLowerCase() === 'pdf';

  return (
    <aside
      aria-label="Citation source inspector"
      role={isWideScreen ? 'complementary' : 'dialog'}
      aria-modal={isWideScreen ? undefined : true}
      aria-labelledby="citation-panel-title"
      data-testid="citation-source-panel"
      className="fixed inset-x-3 top-20 bottom-3 z-50 flex min-w-0 flex-col rounded-xl border border-border bg-card shadow-xl sm:inset-x-auto sm:right-6 sm:w-[min(24rem,calc(100vw-3rem))] min-[1440px]:static min-[1440px]:z-auto min-[1440px]:h-full min-[1440px]:w-80! min-[1440px]:shrink-0 min-[1440px]:shadow-sm"
    >
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <div className="flex items-center gap-2">
          <BookOpenCheck className="h-4 w-4 text-primary" />
          <span id="citation-panel-title" className="text-sm font-semibold text-foreground">
            Source [{citation.citation_id}]
          </span>
        </div>
        <button
          ref={closeButtonRef}
          type="button"
          onClick={onClose}
          aria-label="Close citation panel"
          className="rounded-lg p-2 text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <X className="h-4 w-4" />
        </button>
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
            className="flex items-start gap-2 rounded-lg border border-warning/30 bg-warning/10 p-3 text-xs text-warning"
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
