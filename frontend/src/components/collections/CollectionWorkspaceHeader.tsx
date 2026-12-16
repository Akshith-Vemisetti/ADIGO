import { ArrowLeft, Calendar, FileText, MessageSquareText } from 'lucide-react';
import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';

import type { Collection } from '@/types/collection';

interface CollectionWorkspaceHeaderProps {
  collection: Collection;
  activeTab: 'documents' | 'conversations';
  actions?: ReactNode;
  compact?: boolean;
  heading?: string;
  headingLoading?: boolean;
  showCollectionInBreadcrumb?: boolean;
}

function formatTimestamp(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function CollectionWorkspaceHeader({
  collection,
  activeTab,
  actions,
  compact = false,
  heading,
  headingLoading = false,
  showCollectionInBreadcrumb = false,
}: CollectionWorkspaceHeaderProps) {
  const displayHeading = heading ?? collection.name;
  const tabClass = (active: boolean) =>
    `inline-flex ${compact ? 'min-h-9 gap-1.5 px-2.5 text-xs' : 'min-h-11 gap-2 px-3 text-sm'} items-center border-b-2 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none ${
      active
        ? 'border-primary text-foreground'
        : 'border-transparent text-muted-foreground hover:border-border hover:text-foreground'
    }`;

  return (
    <header className={compact ? 'space-y-1.5' : 'space-y-3'}>
      <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1.5 text-sm">
        <Link
          to="/#collections"
          className={`inline-flex shrink-0 ${compact ? 'min-h-7 text-xs' : 'min-h-9 text-sm'} items-center gap-1.5 rounded-sm text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring`}
        >
          <ArrowLeft aria-hidden="true" className="h-3.5 w-3.5" />
          Collections
        </Link>
        {showCollectionInBreadcrumb ? (
          <>
            <span
              aria-hidden="true"
              className={`${compact ? 'text-xs' : 'text-sm'} shrink-0 text-muted-foreground/70`}
            >
              /
            </span>
            <Link
              to={`/collections/${collection.id}`}
              title={collection.name}
              className={`inline-flex min-w-0 truncate ${compact ? 'min-h-7 text-xs' : 'min-h-9 text-sm'} items-center rounded-sm text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring`}
            >
              <span className="truncate">{collection.name}</span>
            </Link>
          </>
        ) : null}
      </nav>

      <div
        className={
          compact
            ? 'flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between'
            : 'flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between'
        }
      >
        <div className="min-w-0 flex-1">
          {headingLoading ? (
            <div
              data-testid="chat-heading-loading"
              aria-label="Loading conversation title"
              className={`${compact ? 'h-7 sm:h-8' : 'h-8 sm:h-9'} w-48 max-w-full animate-pulse rounded-md bg-muted`}
            />
          ) : (
            <h1
              className={`tracking-tight text-foreground ${
                compact ? 'truncate text-xl sm:text-2xl' : 'break-words text-2xl sm:text-3xl'
              }`}
              title={displayHeading}
              tabIndex={compact ? 0 : undefined}
            >
              {displayHeading}
            </h1>
          )}
          {!compact ? (
            <>
              <p className="mt-1 max-w-3xl break-words text-sm leading-6 text-muted-foreground">
                {collection.description ?? 'No description provided for this collection.'}
              </p>
              <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
                <span className="inline-flex items-center gap-1.5">
                  <FileText aria-hidden="true" className="h-3.5 w-3.5" />
                  {collection.document_count}{' '}
                  {collection.document_count === 1 ? 'document' : 'documents'}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <Calendar aria-hidden="true" className="h-3.5 w-3.5" />
                  Created {formatTimestamp(collection.created_at)}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <Calendar aria-hidden="true" className="h-3.5 w-3.5" />
                  Updated {formatTimestamp(collection.updated_at)}
                </span>
              </div>
            </>
          ) : null}
        </div>
        {actions ? (
          <div
            className={
              compact
                ? 'flex min-w-0 shrink-0 flex-nowrap items-center gap-2'
                : 'flex min-w-0 shrink-0 flex-wrap items-center gap-2'
            }
          >
            {actions}
          </div>
        ) : null}
      </div>

      <nav aria-label="Collection tabs" className="flex gap-1 border-b border-border">
        <Link
          to={`/collections/${collection.id}`}
          aria-current={activeTab === 'documents' ? 'page' : undefined}
          className={tabClass(activeTab === 'documents')}
        >
          <FileText aria-hidden="true" className="h-4 w-4" />
          Documents
        </Link>
        <Link
          to={`/collections/${collection.id}/conversations`}
          aria-current={activeTab === 'conversations' ? 'page' : undefined}
          className={tabClass(activeTab === 'conversations')}
        >
          <MessageSquareText aria-hidden="true" className="h-4 w-4" />
          Conversations
        </Link>
      </nav>
    </header>
  );
}
