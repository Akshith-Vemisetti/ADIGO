import { useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  ArrowLeft,
  BookOpen,
  Check,
  Copy,
  FileWarning,
  Loader2,
  MessageSquareText,
  Send,
  Square,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type SyntheticEvent } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { streamChatMessage } from '@/api/streamChat';
import { CitationPanel } from '@/components/chat/CitationPanel';
import { ConversationSidebar } from '@/components/chat/ConversationSidebar';
import { DocumentFilterControl } from '@/components/chat/DocumentFilterControl';
import { MarkdownAnswer } from '@/components/chat/MarkdownAnswer';
import { ModelSelector } from '@/components/chat/ModelSelector';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import { Textarea } from '@/components/ui/textarea';
import {
  chatKeys,
  useCollectionConversationsQuery,
  useConversationDetailQuery,
  useConversationMessagesQuery,
  useCreateConversationMutation,
  useDeleteConversationMutation,
  useLlmModelsQuery,
  useUpdateConversationMutation,
} from '@/hooks/useChat';
import { useCollectionDetailQuery } from '@/hooks/useCollections';
import { useCollectionDocumentsQuery } from '@/hooks/useDocuments';
import type {
  ChatMessageItem,
  CitationItem,
  LLMModelInfo,
  LLMProviderId,
  StreamStatusStage,
} from '@/types/chat';

interface StreamingDraft {
  clientMessageId: string;
  userContent: string;
  assistantContent: string;
  stage: StreamStatusStage;
  provider: LLMProviderId;
  model: string;
  citations: CitationItem[];
  degraded: boolean;
}

function stageLabel(stage: StreamStatusStage): string {
  switch (stage) {
    case 'loading_memory':
      return 'Loading conversation context';
    case 'planning':
      return 'Planning your question';
    case 'grading_evidence':
      return 'Checking document evidence';
    case 'refining_search':
      return 'Looking for missing details';
    case 'building_context':
      return 'Preparing sources';
    case 'verifying_answer':
      return 'Checking answer and citations';
    case 'revising_answer':
      return 'Revising the answer';
    case 'complete':
      return 'Complete';
    case 'understanding_question':
      return 'Understanding your question…';
    case 'rewriting_query':
      return 'Rewriting the follow-up…';
    case 'searching_documents':
      return 'Searching semantic and keyword matches…';
    case 'fusing_results':
      return 'Combining evidence…';
    case 'diversifying_results':
      return 'Removing duplicate evidence…';
    case 'reranking_evidence':
      return 'Reranking the strongest sources…';
    case 'generating_answer':
    case 'generating':
      return 'Generating the answer…';
    case 'retrieving':
    default:
      return 'Searching documents…';
  }
}

function makeClientMessageId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `msg-${String(Date.now())}-${Math.random().toString(16).slice(2)}`;
}

function modelDisplayLabel(
  provider: LLMProviderId | null,
  model: string | null,
  models: LLMModelInfo[],
): string {
  if (!provider || !model) {
    return 'Assistant';
  }
  const found = models.find((item) => item.provider === provider && item.model === model);
  if (found) {
    return `${found.provider_name} · ${found.display_name}`;
  }
  return `${provider} · ${model}`;
}

function formatFriendlyChatError(
  code: string | undefined,
  message: string,
  retryAfter?: number | null,
): string {
  const waitHint = retryAfter ? ` Please wait ~${String(retryAfter)}s.` : '';
  if (code === 'PROVIDER_RATE_LIMITED') {
    return `Provider temporarily rate-limited.${waitHint} You can retry or switch models.`;
  }
  if (code === 'DAILY_QUOTA_EXCEEDED') {
    return message || 'Daily demo quota reached. Please try again tomorrow.';
  }
  if (code === 'RATE_LIMITED' || code === 'DUPLICATE_SUBMISSION') {
    return message || `Rate limit reached.${waitHint}`;
  }
  if (code === 'PROVIDER_UNAVAILABLE' || code === 'PROVIDER_TIMEOUT') {
    return message || 'Provider temporarily unavailable. Please retry or switch models.';
  }
  if (!code && /failed to fetch|network|offline/i.test(message)) {
    return 'Backend unavailable or offline. Please check your connection and retry.';
  }
  return message;
}

export function ChatPage() {
  const { collectionId = '', conversationId } = useParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();

  const collectionQuery = useCollectionDetailQuery(collectionId);
  const documentsQuery = useCollectionDocumentsQuery(collectionId, {
    page: 1,
    pageSize: 100,
    status: 'completed',
    sortBy: 'created_at',
  });
  const modelsQuery = useLlmModelsQuery();
  const conversationsQuery = useCollectionConversationsQuery(collectionId);

  const conversations = useMemo(
    () => conversationsQuery.data?.items ?? [],
    [conversationsQuery.data?.items],
  );
  const models = useMemo(() => modelsQuery.data ?? [], [modelsQuery.data]);
  const completedDocs = useMemo(
    () => (documentsQuery.data?.items ?? []).filter((doc) => doc.status === 'completed'),
    [documentsQuery.data?.items],
  );

  // Redirect to first existing conversation when visiting /chat without :conversationId
  useEffect(() => {
    if (!conversationId && conversations.length > 0) {
      void navigate(`/collections/${collectionId}/chat/${conversations[0].id}`, { replace: true });
    }
  }, [conversationId, conversations, collectionId, navigate]);

  const activeConvDetailQuery = useConversationDetailQuery(conversationId ?? '');
  const activeConversation = useMemo(() => {
    if (activeConvDetailQuery.data) {
      return activeConvDetailQuery.data;
    }
    return conversations.find((item) => item.id === conversationId) ?? null;
  }, [activeConvDetailQuery.data, conversations, conversationId]);

  const messagesQuery = useConversationMessagesQuery(conversationId ?? '');
  const createConversationMutation = useCreateConversationMutation(collectionId);
  const updateConversationMutation = useUpdateConversationMutation(collectionId);
  const deleteConversationMutation = useDeleteConversationMutation(collectionId);

  const [draftProvider, setDraftProvider] = useState<LLMProviderId>('groq');
  const [draftModel, setDraftModel] = useState<string>('openai/gpt-oss-120b');
  const [draftDocIds, setDraftDocIds] = useState<string[]>([]);

  useEffect(() => {
    if (models.length > 0 && !activeConversation) {
      const def = models.find((item) => item.is_default) ?? models[0];
      setDraftProvider(def.provider);
      setDraftModel(def.model);
    }
  }, [models, activeConversation]);

  const selectedProvider = activeConversation?.provider ?? draftProvider;
  const selectedModel = activeConversation?.model ?? draftModel;
  const selectedDocIds = activeConversation?.selected_document_ids ?? draftDocIds;

  const [questionInput, setQuestionInput] = useState('');
  const [streamingDraft, setStreamingDraft] = useState<StreamingDraft | null>(null);
  const [chatError, setChatError] = useState<{ code?: string; message: string } | null>(null);
  const [failedQuestion, setFailedQuestion] = useState<string | null>(null);
  const [retrievalNotice, setRetrievalNotice] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<CitationItem | null>(null);
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const isSubmittingRef = useRef(false);
  const messagesContainerRef = useRef<HTMLDivElement | null>(null);
  const shouldStickToBottomRef = useRef(true);

  const persistedMessages: ChatMessageItem[] = useMemo(
    () => messagesQuery.data?.items ?? [],
    [messagesQuery.data?.items],
  );

  // Clear citation inspector when switching conversations
  useEffect(() => {
    setActiveCitation(null);
    setChatError(null);
    setRetrievalNotice(null);
  }, [conversationId]);

  // Abort active stream if unmounting
  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  // Controlled auto-scroll only while near bottom
  useEffect(() => {
    const container = messagesContainerRef.current;
    if (!container || !shouldStickToBottomRef.current) {
      return;
    }
    container.scrollTop = container.scrollHeight;
  }, [persistedMessages.length, streamingDraft?.assistantContent, streamingDraft?.stage]);

  const handleScroll = () => {
    const container = messagesContainerRef.current;
    if (!container) {
      return;
    }
    const distanceFromBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight;
    shouldStickToBottomRef.current = distanceFromBottom < 96;
  };

  const handleCreateNewChat = async () => {
    setChatError(null);
    const defaultModelInfo = models.find((item) => item.is_default) ?? models.at(0);
    const created = await createConversationMutation.mutateAsync({
      provider: defaultModelInfo?.provider ?? 'groq',
      model: defaultModelInfo?.model ?? 'openai/gpt-oss-120b',
      selected_document_ids: [],
    });
    void navigate(`/collections/${collectionId}/chat/${created.id}`);
  };

  const handleModelChange = async (provider: LLMProviderId, model: string) => {
    setChatError(null);
    if (!activeConversation) {
      setDraftProvider(provider);
      setDraftModel(model);
      return;
    }
    try {
      await updateConversationMutation.mutateAsync({
        conversationId: activeConversation.id,
        payload: { provider, model },
      });
    } catch (error) {
      setChatError({
        code: error instanceof ApiError ? error.code : undefined,
        message: error instanceof ApiError ? error.message : 'Unable to switch model right now.',
      });
    }
  };

  const handleDocumentFilterChange = async (nextIds: string[]) => {
    setChatError(null);
    if (!activeConversation) {
      setDraftDocIds(nextIds);
      return;
    }
    try {
      await updateConversationMutation.mutateAsync({
        conversationId: activeConversation.id,
        payload: { selected_document_ids: nextIds },
      });
    } catch (error) {
      setChatError({
        code: error instanceof ApiError ? error.code : undefined,
        message:
          error instanceof ApiError ? error.message : 'Unable to update document filter right now.',
      });
    }
  };

  const handleDeleteConversation = async (targetId: string) => {
    await deleteConversationMutation.mutateAsync(targetId);
    if (targetId === conversationId) {
      const remaining = conversations.filter((item) => item.id !== targetId);
      if (remaining.length > 0) {
        void navigate(`/collections/${collectionId}/chat/${remaining[0].id}`, { replace: true });
      } else {
        void navigate(`/collections/${collectionId}/chat`, { replace: true });
      }
    }
  };

  const handleStopGeneration = () => {
    abortControllerRef.current?.abort();
  };

  const handleCopyAnswer = async (messageId: string, content: string) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedMessageId(messageId);
      window.setTimeout(() => {
        setCopiedMessageId((current) => (current === messageId ? null : current));
      }, 1800);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  const submitQuestionText = async (rawText: string) => {
    const trimmed = rawText.trim();
    if (!trimmed || streamingDraft || isSubmittingRef.current || completedDocs.length === 0) {
      return;
    }

    isSubmittingRef.current = true;
    setChatError(null);
    setFailedQuestion(null);
    setRetrievalNotice(null);
    shouldStickToBottomRef.current = true;

    let targetConversation = activeConversation;
    if (!targetConversation) {
      try {
        targetConversation = await createConversationMutation.mutateAsync({
          provider: selectedProvider,
          model: selectedModel,
          selected_document_ids: selectedDocIds,
        });
        void navigate(`/collections/${collectionId}/chat/${targetConversation.id}`, {
          replace: true,
        });
      } catch (error) {
        setChatError({
          code: error instanceof ApiError ? error.code : undefined,
          message:
            error instanceof ApiError ? error.message : 'Unable to start a conversation right now.',
        });
        return;
      }
    }

    const clientMessageId = makeClientMessageId();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setQuestionInput('');
    setStreamingDraft({
      clientMessageId,
      userContent: trimmed,
      assistantContent: '',
      stage: 'loading_memory',
      provider: targetConversation.provider,
      model: targetConversation.model,
      citations: [],
      degraded: false,
    });

    try {
      await streamChatMessage({
        conversationId: targetConversation.id,
        content: trimmed,
        clientMessageId,
        signal: controller.signal,
        handlers: {
          onStatus: (statusPayload) => {
            setStreamingDraft((prev) =>
              prev
                ? {
                    ...prev,
                    stage: statusPayload.stage,
                    provider: statusPayload.provider ?? prev.provider,
                    model: statusPayload.model ?? prev.model,
                    degraded: Boolean(statusPayload.degraded) || prev.degraded,
                  }
                : null,
            );
          },
          onToken: (delta) => {
            setStreamingDraft((prev) =>
              prev ? { ...prev, assistantContent: prev.assistantContent + delta } : null,
            );
          },
          onCitations: (citations) => {
            setStreamingDraft((prev) => (prev ? { ...prev, citations } : null));
          },
          onDone: (donePayload) => {
            // Replace provisional streaming text with canonical validated answer
            setStreamingDraft((prev) =>
              prev
                ? {
                    ...prev,
                    assistantContent: donePayload.content,
                    citations: donePayload.citations,
                    provider: donePayload.provider,
                    model: donePayload.model,
                    degraded: Boolean(donePayload.degraded) || prev.degraded,
                  }
                : null,
            );
            if (donePayload.insufficient_evidence) {
              setRetrievalNotice('The selected documents do not support an answer.');
            } else if (donePayload.degraded) {
              setRetrievalNotice('Some retrieval or verification steps were unavailable.');
            }
          },
          onError: (errPayload) => {
            setFailedQuestion(trimmed);
            setChatError({
              code: errPayload.code,
              message: formatFriendlyChatError(
                errPayload.code,
                errPayload.message,
                errPayload.retry_after_seconds,
              ),
            });
          },
        },
      });
      await Promise.all([
        queryClient.invalidateQueries({
          queryKey: chatKeys.messages(targetConversation.id),
        }),
        queryClient.invalidateQueries({
          queryKey: chatKeys.conversationDetail(targetConversation.id),
        }),
        queryClient.invalidateQueries({
          queryKey: chatKeys.collectionConversations(collectionId),
        }),
        queryClient.invalidateQueries({
          queryKey: chatKeys.recentConversations(),
        }),
      ]);
    } catch (error) {
      if (controller.signal.aborted) {
        await queryClient.invalidateQueries({
          queryKey: chatKeys.messages(targetConversation.id),
        });
      } else {
        setFailedQuestion(trimmed);
        const rawMsg =
          error instanceof ApiError
            ? error.message
            : error instanceof Error
              ? error.message
              : 'Streaming connection failed. Please try again.';
        const code = error instanceof ApiError ? error.code : undefined;
        setChatError({
          code,
          message: formatFriendlyChatError(code, rawMsg),
        });
      }
    } finally {
      isSubmittingRef.current = false;
      setStreamingDraft(null);
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  };

  const handleSubmitQuestion = async (event?: SyntheticEvent) => {
    event?.preventDefault();
    await submitQuestionText(questionInput);
  };

  const handleRetryFailedMessage = async () => {
    if (!failedQuestion) {
      return;
    }
    await submitQuestionText(failedQuestion);
  };

  if (collectionQuery.isPending) {
    return (
      <div className="mx-auto max-w-6xl space-y-4" data-testid="chat-page-loading">
        <div className="h-10 w-56 animate-pulse rounded-lg bg-muted" />
        <div className="h-[32rem] animate-pulse rounded-xl bg-muted" />
      </div>
    );
  }

  if (collectionQuery.isError) {
    return (
      <div className="mx-auto max-w-4xl space-y-4">
        <Link to="/">
          <Button variant="ghost" size="sm">
            <ArrowLeft className="h-4 w-4" />
            Back to Dashboard
          </Button>
        </Link>
        <Card>
          <CardContent className="py-12 text-center">
            <p className="text-sm font-medium text-foreground" role="alert">
              {collectionQuery.error instanceof ApiError
                ? collectionQuery.error.message
                : 'Knowledge collection could not be loaded.'}
            </p>
          </CardContent>
        </Card>
      </div>
    );
  }

  const collection = collectionQuery.data;
  const alternativeModel = models.find(
    (item) => item.configured && item.provider !== selectedProvider,
  );
  const canAsk = completedDocs.length > 0 && !streamingDraft;
  const isSelectedProviderConfigured =
    models.length === 0 ||
    Boolean(models.find((m) => m.provider === selectedProvider && m.configured));

  return (
    <div className="mx-auto flex h-[calc(100vh-7.5rem)] max-w-7xl flex-col gap-3">
      {/* Top collection bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card px-4 py-3">
        <div className="flex min-w-0 items-center gap-3">
          <Link to={`/collections/${collection.id}`}>
            <Button variant="ghost" size="sm">
              <ArrowLeft className="h-4 w-4" />
              Documents
            </Button>
          </Link>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 shrink-0 text-primary" />
              <h1 className="truncate text-base font-semibold text-foreground">
                {collection.name}
              </h1>
            </div>
            <p className="text-xs text-muted-foreground">
              {completedDocs.length} completed{' '}
              {completedDocs.length === 1 ? 'document' : 'documents'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <DocumentFilterControl
            completedDocuments={completedDocs}
            selectedDocumentIds={selectedDocIds}
            disabled={Boolean(streamingDraft)}
            onUpdateSelection={handleDocumentFilterChange}
          />
          <ModelSelector
            models={models}
            selectedProvider={selectedProvider}
            selectedModel={selectedModel}
            isStreaming={Boolean(streamingDraft)}
            onSelectModel={(prov, mod) => {
              void handleModelChange(prov, mod);
            }}
          />
        </div>
      </div>

      {/* Main 2/3-pane chat workspace */}
      <div className="flex min-h-0 flex-1 flex-col gap-3 md:flex-row">
        <ConversationSidebar
          conversations={conversations}
          activeConversationId={conversationId}
          isLoading={conversationsQuery.isPending}
          isCreating={createConversationMutation.isPending}
          onCreateConversation={() => {
            void handleCreateNewChat();
          }}
          onSelectConversation={(targetId) => {
            void navigate(`/collections/${collectionId}/chat/${targetId}`);
          }}
          onRenameConversation={async (targetId, nextTitle) => {
            await updateConversationMutation.mutateAsync({
              conversationId: targetId,
              payload: { title: nextTitle },
            });
          }}
          onDeleteConversation={handleDeleteConversation}
        />

        <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-border bg-card">
          {/* Messages feed */}
          <div
            ref={messagesContainerRef}
            onScroll={handleScroll}
            className="flex-1 space-y-4 overflow-y-auto p-4 sm:p-5"
          >
            {completedDocs.length === 0 && !documentsQuery.isPending ? (
              <div
                data-testid="no-completed-documents-state"
                className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border bg-muted/30 px-6 py-10 text-center"
              >
                <FileWarning className="h-9 w-9 text-amber-500" />
                <h2 className="mt-3 text-base font-semibold text-foreground">
                  No completed documents available
                </h2>
                <p className="mt-1 max-w-md text-xs text-muted-foreground">
                  Upload and wait for at least one document to finish indexing before asking
                  grounded questions.
                </p>
                <Link to={`/collections/${collection.id}`} className="mt-4">
                  <Button variant="outline" size="sm">
                    Manage documents
                  </Button>
                </Link>
              </div>
            ) : messagesQuery.isPending && conversationId ? (
              <div className="space-y-3" data-testid="messages-loading">
                <div className="h-14 w-2/3 animate-pulse rounded-xl bg-muted" />
                <div className="h-24 w-3/4 animate-pulse rounded-xl bg-muted" />
              </div>
            ) : persistedMessages.length === 0 && !streamingDraft ? (
              <div className="flex h-full min-h-48 flex-col items-center justify-center text-center">
                <MessageSquareText className="h-9 w-9 text-primary/60" />
                <h2 className="mt-3 text-base font-semibold text-foreground">
                  Ask a grounded research question
                </h2>
                <p className="mt-1 max-w-md text-xs text-muted-foreground">
                  Answers are generated strictly from your indexed documents with clickable [1]
                  source citations.
                </p>
              </div>
            ) : (
              <>
                {persistedMessages.map((msg) => {
                  if (msg.role === 'user') {
                    return (
                      <div key={msg.id} className="flex justify-end">
                        <div className="max-w-[85%] rounded-2xl bg-primary px-4 py-2.5 text-sm text-primary-foreground shadow-xs sm:max-w-[75%]">
                          <p className="whitespace-pre-wrap">{msg.content}</p>
                        </div>
                      </div>
                    );
                  }

                  const providerLabel = modelDisplayLabel(msg.provider, msg.model, models);
                  const hasCitations = msg.citations.length > 0;
                  return (
                    <div
                      key={msg.id}
                      className="flex justify-start"
                      data-testid={`assistant-msg-${msg.id}`}
                    >
                      <div className="w-full max-w-[92%] space-y-2.5 rounded-2xl border border-border bg-background p-4 shadow-xs sm:max-w-[85%]">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge variant="secondary" data-testid="assistant-model-badge">
                              {providerLabel}
                            </Badge>
                            {msg.status === 'cancelled' ? (
                              <Badge variant="warning">Generation stopped</Badge>
                            ) : msg.status === 'failed' ? (
                              <Badge variant="danger">{msg.error_code ?? 'Failed'}</Badge>
                            ) : null}
                          </div>

                          {msg.content ? (
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => {
                                void handleCopyAnswer(msg.id, msg.content);
                              }}
                              aria-label="Copy answer"
                              className="h-7 px-2 text-xs"
                            >
                              {copiedMessageId === msg.id ? (
                                <>
                                  <Check className="h-3.5 w-3.5 text-emerald-500" />
                                  Copied
                                </>
                              ) : (
                                <>
                                  <Copy className="h-3.5 w-3.5" />
                                  Copy
                                </>
                              )}
                            </Button>
                          ) : null}
                        </div>

                        {msg.content ? (
                          <MarkdownAnswer
                            content={msg.content}
                            citations={msg.citations}
                            onSelectCitation={setActiveCitation}
                          />
                        ) : msg.status === 'failed' ? (
                          <p className="text-xs text-rose-600 dark:text-rose-400">
                            Response generation failed ({msg.error_code ?? 'ERROR'}).
                          </p>
                        ) : null}

                        {hasCitations ? (
                          <div className="flex flex-wrap gap-1.5 border-t border-border pt-2.5">
                            {msg.citations.map((cit) => (
                              <button
                                key={`${msg.id}-cit-${String(cit.citation_id)}`}
                                type="button"
                                onClick={() => {
                                  setActiveCitation(cit);
                                }}
                                data-testid={`source-chip-${String(cit.citation_id)}`}
                                className="inline-flex items-center gap-1 rounded-md border border-border bg-muted/60 px-2 py-1 text-[11px] font-medium text-foreground transition-colors hover:bg-accent cursor-pointer"
                              >
                                <span className="font-semibold text-primary">
                                  [{cit.citation_id}]
                                </span>
                                <span className="max-w-36 truncate">{cit.document_name}</span>
                                {cit.file_type === 'pdf' && cit.page_number !== null ? (
                                  <span className="text-muted-foreground">p.{cit.page_number}</span>
                                ) : null}
                              </button>
                            ))}
                          </div>
                        ) : msg.status === 'completed' ? (
                          <p className="border-t border-border pt-2 text-[11px] text-muted-foreground">
                            No document citations attached to this response.
                          </p>
                        ) : null}
                      </div>
                    </div>
                  );
                })}

                {streamingDraft ? (
                  <>
                    <div className="flex justify-end">
                      <div className="max-w-[85%] rounded-2xl bg-primary px-4 py-2.5 text-sm text-primary-foreground shadow-xs sm:max-w-[75%]">
                        <p className="whitespace-pre-wrap">{streamingDraft.userContent}</p>
                      </div>
                    </div>
                    <div className="flex justify-start" data-testid="streaming-assistant-bubble">
                      <div className="w-full max-w-[92%] space-y-2.5 rounded-2xl border border-primary/40 bg-background p-4 shadow-xs sm:max-w-[85%]">
                        <div className="flex items-center justify-between gap-2">
                          <Badge variant="secondary">
                            {modelDisplayLabel(
                              streamingDraft.provider,
                              streamingDraft.model,
                              models,
                            )}
                          </Badge>
                          <span
                            data-testid="streaming-status-indicator"
                            className="inline-flex items-center gap-1.5 text-xs text-primary"
                          >
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            {stageLabel(streamingDraft.stage)}
                          </span>
                        </div>
                        {streamingDraft.assistantContent ? (
                          <MarkdownAnswer
                            content={streamingDraft.assistantContent}
                            citations={streamingDraft.citations}
                            onSelectCitation={setActiveCitation}
                          />
                        ) : null}
                      </div>
                    </div>
                  </>
                ) : null}
              </>
            )}
          </div>

          {retrievalNotice ? (
            <div
              role="status"
              data-testid="degraded-retrieval-notice"
              className="mx-4 mb-2 flex items-center justify-between gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300"
            >
              <span>{retrievalNotice}</span>
              <button
                type="button"
                onClick={() => {
                  setRetrievalNotice(null);
                }}
                className="font-medium underline cursor-pointer"
              >
                Dismiss
              </button>
            </div>
          ) : null}

          {/* Safe provider error / rate-limit alert */}
          {chatError ? (
            <div
              role="alert"
              data-testid="chat-error-banner"
              className="mx-4 mb-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-300"
            >
              <div className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>
                  {chatError.message}
                  {chatError.code ? ` (${chatError.code})` : ''}
                </span>
              </div>
              <div className="flex items-center gap-2">
                {failedQuestion ? (
                  <Button
                    size="sm"
                    variant="outline"
                    data-testid="retry-failed-message-button"
                    onClick={() => {
                      void handleRetryFailedMessage();
                    }}
                  >
                    Retry
                  </Button>
                ) : null}
                {alternativeModel ? (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      void handleModelChange(alternativeModel.provider, alternativeModel.model);
                    }}
                  >
                    Switch to {alternativeModel.display_name}
                  </Button>
                ) : null}
              </div>
            </div>
          ) : null}

          {/* Question composer */}
          <form
            onSubmit={(event) => {
              void handleSubmitQuestion(event);
            }}
            className="border-t border-border p-3 sm:p-4"
          >
            <div className="flex items-end gap-2">
              <Textarea
                value={questionInput}
                onChange={(event) => {
                  setQuestionInput(event.target.value);
                }}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey) {
                    event.preventDefault();
                    void handleSubmitQuestion();
                  }
                }}
                placeholder={
                  completedDocs.length === 0
                    ? 'Upload and complete document ingestion to ask questions...'
                    : 'Ask a grounded question about your documents...'
                }
                disabled={completedDocs.length === 0 || Boolean(streamingDraft)}
                rows={2}
                aria-label="Ask a question"
                data-testid="chat-question-input"
                className="min-h-11 resize-none"
              />
              {streamingDraft ? (
                <Button
                  type="button"
                  variant="outline"
                  onClick={handleStopGeneration}
                  data-testid="stop-generation-button"
                  className="shrink-0"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  Stop
                </Button>
              ) : (
                <Button
                  type="submit"
                  disabled={!canAsk || !questionInput.trim() || !isSelectedProviderConfigured}
                  data-testid="send-question-button"
                  className="shrink-0"
                >
                  <Send className="h-4 w-4" />
                  Send
                </Button>
              )}
            </div>
          </form>
        </div>

        {activeCitation ? (
          <CitationPanel
            citation={activeCitation}
            onClose={() => {
              setActiveCitation(null);
            }}
          />
        ) : null}
      </div>
    </div>
  );
}
