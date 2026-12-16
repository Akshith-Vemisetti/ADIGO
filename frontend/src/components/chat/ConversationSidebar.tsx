import {
  Check,
  MessageSquarePlus,
  MessageSquareText,
  MoreHorizontal,
  Pencil,
  Trash2,
  X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { cn } from '@/lib/utils';
import type { ConversationItem } from '@/types/chat';

interface ConversationHistoryProps {
  collectionId: string;
  conversations: ConversationItem[];
  activeConversationId?: string;
  isLoading: boolean;
  isCreating: boolean;
  isCollapsed: boolean;
  loadError?: string | null;
  heading?: string;
  sectionLabel?: string;
  className?: string;
  variant?: 'sidebar' | 'page';
  onCreateConversation: () => void;
  onRenameConversation: (conversationId: string, title: string) => Promise<void>;
  onDeleteConversation: (conversationId: string) => Promise<void>;
}

export function ConversationHistory({
  collectionId,
  conversations,
  activeConversationId,
  isLoading,
  isCreating,
  isCollapsed,
  loadError,
  heading = 'Recent chats',
  sectionLabel = 'Recent conversations',
  className,
  variant = 'sidebar',
  onCreateConversation,
  onRenameConversation,
  onDeleteConversation,
}: ConversationHistoryProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState('');
  const [deletingConversation, setDeletingConversation] = useState<ConversationItem | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [openActionsId, setOpenActionsId] = useState<string | null>(null);
  const actionButtonRefs = useRef(new Map<string, HTMLButtonElement>());

  useEffect(() => {
    if (!openActionsId) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        const trigger = actionButtonRefs.current.get(openActionsId);
        setOpenActionsId(null);
        trigger?.focus();
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [openActionsId]);

  const startRename = (conversation: ConversationItem) => {
    setActionError(null);
    setEditingId(conversation.id);
    setDraftTitle(conversation.title);
  };

  const commitRename = async (conversationId: string) => {
    const cleaned = draftTitle.trim();
    if (!cleaned) {
      setEditingId(null);
      return;
    }

    try {
      await onRenameConversation(conversationId, cleaned);
      setEditingId(null);
      setActionError(null);
    } catch (error) {
      setActionError(
        error instanceof ApiError ? error.message : 'Unable to rename this conversation.',
      );
    }
  };

  const confirmDelete = async () => {
    if (!deletingConversation) {
      return;
    }

    setIsDeleting(true);
    setActionError(null);
    try {
      await onDeleteConversation(deletingConversation.id);
      setDeletingConversation(null);
    } catch (error) {
      setActionError(
        error instanceof ApiError ? error.message : 'Unable to delete this conversation.',
      );
    } finally {
      setIsDeleting(false);
    }
  };

  return (
    <section
      aria-label={sectionLabel}
      aria-busy={isLoading}
      className={cn(
        variant === 'page' ? 'space-y-3' : 'space-y-2 border-t border-border px-2 py-3',
        className,
      )}
    >
      <div
        className={cn(
          'flex min-h-9 items-center justify-between gap-2 px-1',
          isCollapsed && variant === 'sidebar' && 'lg:justify-center',
        )}
      >
        <h3
          className={cn(
            variant === 'page'
              ? 'text-xl font-semibold text-foreground'
              : 'truncate text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground',
            isCollapsed && variant === 'sidebar' && 'lg:sr-only',
          )}
        >
          {heading}
        </h3>
        <Button
          size={isCollapsed && variant === 'sidebar' ? 'icon' : 'sm'}
          variant={isCollapsed && variant === 'sidebar' ? 'ghost' : 'outline'}
          onClick={onCreateConversation}
          disabled={isCreating}
          aria-label={isCreating ? 'Creating new chat' : 'New chat'}
          title="New chat"
          data-testid="new-conversation-button"
          className={cn('shrink-0', isCollapsed && variant === 'sidebar' && 'lg:h-9 lg:w-9')}
        >
          <MessageSquarePlus aria-hidden="true" className="h-4 w-4 shrink-0" />
          <span className={cn(isCollapsed && variant === 'sidebar' && 'lg:sr-only')}>New chat</span>
        </Button>
      </div>

      {actionError ? (
        <p role="alert" className="px-2 text-xs text-danger">
          {actionError}
        </p>
      ) : null}

      {isLoading ? (
        <div className="space-y-2 px-2 py-1" aria-label="Loading conversations">
          {[0, 1, 2].map((item) => (
            <div
              key={item}
              className="h-10 animate-pulse rounded-md bg-muted motion-reduce:animate-none"
            />
          ))}
        </div>
      ) : loadError ? (
        <p
          role="alert"
          className={cn('px-2 py-2 text-xs text-danger', isCollapsed && 'lg:sr-only')}
        >
          {loadError}
        </p>
      ) : conversations.length === 0 ? (
        <p
          className={cn(
            'px-2 py-3 text-xs leading-5 text-muted-foreground',
            isCollapsed && 'lg:sr-only',
          )}
        >
          No conversations yet. Start a new chat to ask grounded questions.
        </p>
      ) : (
        <ul className="space-y-1">
          {conversations.map((conversation) => {
            const isActive = conversation.id === activeConversationId;
            const isEditing = editingId === conversation.id;
            const provider = conversation.provider === 'groq' ? 'Groq' : 'Gemini';
            const messageLabel = `${String(conversation.message_count)} ${
              conversation.message_count === 1 ? 'message' : 'messages'
            }`;

            return (
              <li
                key={conversation.id}
                className={cn(
                  'min-w-0 rounded-lg px-1 py-1',
                  isActive ? 'bg-accent text-accent-foreground' : 'hover:bg-accent/60',
                )}
              >
                {isEditing ? (
                  <form
                    className="flex min-w-0 items-center gap-1"
                    onSubmit={(event) => {
                      event.preventDefault();
                      void commitRename(conversation.id);
                    }}
                  >
                    <Input
                      value={draftTitle}
                      onChange={(event) => {
                        setDraftTitle(event.target.value);
                      }}
                      aria-label="Conversation title"
                      className="h-9 min-w-0 text-xs"
                      autoFocus
                    />
                    <Button type="submit" variant="ghost" size="icon" aria-label="Save title">
                      <Check className="h-4 w-4" />
                    </Button>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      aria-label="Cancel rename"
                      onClick={() => {
                        setEditingId(null);
                      }}
                    >
                      <X className="h-4 w-4" />
                    </Button>
                  </form>
                ) : (
                  <>
                    <div className="flex min-w-0 items-center gap-1">
                      <Link
                        to={`/collections/${collectionId}/chat/${conversation.id}`}
                        aria-current={isActive ? 'page' : undefined}
                        aria-label={`${conversation.title}, ${provider}, ${messageLabel}`}
                        title={conversation.title}
                        data-testid={`conversation-item-${conversation.id}`}
                        className={cn(
                          'flex min-h-10 min-w-0 flex-1 items-center gap-2 rounded-md px-2 text-left text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
                          isCollapsed && 'lg:justify-center lg:px-0',
                          isActive
                            ? 'text-foreground'
                            : 'text-muted-foreground hover:text-foreground',
                        )}
                      >
                        <span
                          aria-hidden="true"
                          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-background text-primary"
                        >
                          <MessageSquareText className="h-3.5 w-3.5" />
                        </span>
                        <span className={cn('min-w-0 flex-1', isCollapsed && 'lg:sr-only')}>
                          <span className="block truncate font-medium">{conversation.title}</span>
                          <span className="mt-0.5 block truncate text-[11px] text-muted-foreground">
                            {provider} · {messageLabel}
                          </span>
                        </span>
                      </Link>

                      <div className="shrink-0">
                        {!isCollapsed ? (
                          <button
                            type="button"
                            ref={(element) => {
                              if (element) {
                                actionButtonRefs.current.set(conversation.id, element);
                              } else {
                                actionButtonRefs.current.delete(conversation.id);
                              }
                            }}
                            aria-expanded={openActionsId === conversation.id}
                            aria-controls={`conversation-actions-${conversation.id}`}
                            aria-label={`Actions for ${conversation.title}`}
                            title={`Actions for ${conversation.title}`}
                            onClick={() => {
                              setOpenActionsId((current) =>
                                current === conversation.id ? null : conversation.id,
                              );
                            }}
                            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md text-muted-foreground hover:bg-background hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                          >
                            <MoreHorizontal className="h-4 w-4" />
                          </button>
                        ) : null}
                        {openActionsId === conversation.id && !isCollapsed ? (
                          <div
                            id={`conversation-actions-${conversation.id}`}
                            role="group"
                            aria-label={`Actions for ${conversation.title}`}
                            className="flex flex-wrap gap-1 px-2 pb-1 pt-1"
                          >
                            <Button
                              type="button"
                              size="sm"
                              variant="ghost"
                              onClick={() => {
                                setOpenActionsId(null);
                                startRename(conversation);
                              }}
                              aria-label={`Rename ${conversation.title}`}
                            >
                              <Pencil className="h-3.5 w-3.5" />
                              <span>Rename</span>
                            </Button>
                            <Button
                              type="button"
                              size="sm"
                              variant="ghost"
                              className="text-danger hover:bg-danger/10 hover:text-danger"
                              onClick={() => {
                                setOpenActionsId(null);
                                setActionError(null);
                                setDeletingConversation(conversation);
                              }}
                              aria-label={`Delete ${conversation.title}`}
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              <span>Delete</span>
                            </Button>
                          </div>
                        ) : null}
                      </div>
                    </div>
                  </>
                )}
              </li>
            );
          })}
        </ul>
      )}

      <Dialog
        open={Boolean(deletingConversation)}
        onClose={() => {
          if (!isDeleting) {
            setDeletingConversation(null);
          }
        }}
        title="Delete Conversation"
        description="This permanently removes the chat messages but keeps your collection documents intact."
      >
        <div className="space-y-4">
          <p className="text-sm text-muted-foreground">
            Delete{' '}
            <span className="font-semibold text-foreground">{deletingConversation?.title}</span>?
          </p>
          {actionError ? (
            <p role="alert" className="text-sm text-danger">
              {actionError}
            </p>
          ) : null}
          <div className="flex justify-end gap-2">
            <Button
              variant="outline"
              disabled={isDeleting}
              onClick={() => {
                setDeletingConversation(null);
              }}
            >
              Cancel
            </Button>
            <Button
              disabled={isDeleting}
              data-testid="confirm-delete-conversation-button"
              onClick={() => {
                void confirmDelete();
              }}
              variant="destructive"
            >
              {isDeleting ? 'Deleting...' : 'Delete'}
            </Button>
          </div>
        </div>
      </Dialog>
    </section>
  );
}
