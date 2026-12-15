import { Check, MessageSquarePlus, Pencil, Trash2, X } from 'lucide-react';
import { useState } from 'react';

import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { cn } from '@/lib/utils';
import type { ConversationItem } from '@/types/chat';

interface ConversationSidebarProps {
  conversations: ConversationItem[];
  activeConversationId?: string;
  isLoading: boolean;
  isCreating: boolean;
  onCreateConversation: () => void;
  onSelectConversation: (conversationId: string) => void;
  onRenameConversation: (conversationId: string, title: string) => Promise<void>;
  onDeleteConversation: (conversationId: string) => Promise<void>;
}

export function ConversationSidebar({
  conversations,
  activeConversationId,
  isLoading,
  isCreating,
  onCreateConversation,
  onSelectConversation,
  onRenameConversation,
  onDeleteConversation,
}: ConversationSidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState('');
  const [deletingConv, setDeletingConv] = useState<ConversationItem | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);

  const startRename = (conv: ConversationItem) => {
    setEditingId(conv.id);
    setDraftTitle(conv.title);
  };

  const commitRename = async (conversationId: string) => {
    const cleaned = draftTitle.trim();
    if (!cleaned) {
      setEditingId(null);
      return;
    }
    await onRenameConversation(conversationId, cleaned);
    setEditingId(null);
  };

  const confirmDelete = async () => {
    if (!deletingConv) {
      return;
    }
    setIsDeleting(true);
    try {
      await onDeleteConversation(deletingConv.id);
      setDeletingConv(null);
    } finally {
      setIsDeleting(false);
    }
  };

  return (
    <aside
      aria-label="Collection conversations"
      className="flex h-full w-full flex-col rounded-xl border border-border bg-card md:w-64 lg:w-72"
    >
      <div className="flex items-center justify-between border-b border-border p-3">
        <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Conversations
        </span>
        <Button
          size="sm"
          onClick={onCreateConversation}
          disabled={isCreating}
          data-testid="new-conversation-button"
        >
          <MessageSquarePlus className="h-3.5 w-3.5" />
          New chat
        </Button>
      </div>

      <div className="flex-1 space-y-1 overflow-y-auto p-2">
        {isLoading ? (
          <div className="space-y-2 p-2">
            {[1, 2, 3].map((idx) => (
              <div key={idx} className="h-12 animate-pulse rounded-lg bg-muted" />
            ))}
          </div>
        ) : conversations.length === 0 ? (
          <div className="px-3 py-8 text-center text-xs text-muted-foreground">
            No conversations yet. Start a new chat to ask grounded questions.
          </div>
        ) : (
          conversations.map((conv) => {
            const isActive = conv.id === activeConversationId;
            const isEditing = editingId === conv.id;

            return (
              <div
                key={conv.id}
                className={cn(
                  'group flex items-center gap-1 rounded-lg px-2.5 py-2 text-sm transition-colors',
                  isActive ? 'bg-primary/10 text-primary' : 'text-foreground hover:bg-accent/70',
                )}
              >
                {isEditing ? (
                  <form
                    className="flex flex-1 items-center gap-1"
                    onSubmit={(event) => {
                      event.preventDefault();
                      void commitRename(conv.id);
                    }}
                  >
                    <Input
                      value={draftTitle}
                      onChange={(event) => {
                        setDraftTitle(event.target.value);
                      }}
                      aria-label="Conversation title"
                      className="h-7 text-xs"
                      autoFocus
                    />
                    <Button type="submit" variant="ghost" size="icon" aria-label="Save title">
                      <Check className="h-3.5 w-3.5" />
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
                      <X className="h-3.5 w-3.5" />
                    </Button>
                  </form>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        onSelectConversation(conv.id);
                      }}
                      data-testid={`conversation-item-${conv.id}`}
                      className="min-w-0 flex-1 text-left cursor-pointer"
                    >
                      <p className="truncate text-xs font-medium">{conv.title}</p>
                      <p className="mt-0.5 truncate text-[11px] text-muted-foreground">
                        {conv.provider === 'groq' ? 'Groq' : 'Gemini'} · {conv.message_count} msgs
                      </p>
                    </button>

                    <div className="flex shrink-0 items-center gap-0.5 opacity-80 group-hover:opacity-100">
                      <button
                        type="button"
                        onClick={() => {
                          startRename(conv);
                        }}
                        aria-label={`Rename ${conv.title}`}
                        className="rounded p-1 text-muted-foreground hover:bg-background hover:text-foreground cursor-pointer"
                      >
                        <Pencil className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setDeletingConv(conv);
                        }}
                        aria-label={`Delete ${conv.title}`}
                        className="rounded p-1 text-muted-foreground hover:bg-rose-500/10 hover:text-rose-600 cursor-pointer"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  </>
                )}
              </div>
            );
          })
        )}
      </div>

      <Dialog
        open={Boolean(deletingConv)}
        onClose={() => {
          if (!isDeleting) {
            setDeletingConv(null);
          }
        }}
        title="Delete Conversation"
        description="This permanently removes the chat messages but keeps your collection documents intact."
      >
        <div className="space-y-4">
          <p className="text-sm text-muted-foreground">
            Delete <span className="font-semibold text-foreground">{deletingConv?.title}</span>?
          </p>
          <div className="flex justify-end gap-2">
            <Button
              variant="outline"
              disabled={isDeleting}
              onClick={() => {
                setDeletingConv(null);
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
              className="bg-rose-600 text-white hover:bg-rose-700"
            >
              {isDeleting ? 'Deleting...' : 'Delete'}
            </Button>
          </div>
        </div>
      </Dialog>
    </aside>
  );
}
