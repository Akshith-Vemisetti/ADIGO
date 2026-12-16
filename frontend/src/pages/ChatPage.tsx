import { useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  ArrowLeft,
  Check,
  Copy,
  FileWarning,
  History,
  Loader2,
  MessageSquarePlus,
  MessageSquareText,
  Send,
  Square,
} from 'lucide-react';
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type SyntheticEvent,
} from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';

import { ApiError } from '@/api/client';
import { streamChatMessage } from '@/api/streamChat';
import { CitationPanel } from '@/components/chat/CitationPanel';
import { DocumentFilterControl } from '@/components/chat/DocumentFilterControl';
import { MarkdownAnswer } from '@/components/chat/MarkdownAnswer';
import { ModelSelector } from '@/components/chat/ModelSelector';
import { CollectionWorkspaceHeader } from '@/components/collections/CollectionWorkspaceHeader';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import { Dialog } from '@/components/ui/dialog';
import { Textarea } from '@/components/ui/textarea';
import {
  chatKeys,
  useCollectionConversationsQuery,
  useConversationDetailQuery,
  useConversationMessagesQuery,
  useCreateConversationMutation,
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
    if (activeConvDetailQuery.data && activeConvDetailQuery.data.id === conversationId) {
      return activeConvDetailQuery.data;
    }
    return conversations.find((item) => item.id === conversationId) ?? null;
  }, [activeConvDetailQuery.data, conversations, conversationId]);
  const isTitleLoading =
    Boolean(conversationId) &&
    !activeConversation &&
    (activeConvDetailQuery.isPending || conversationsQuery.isPending);
  const chatHeading = activeConversation
    ? activeConversation.title.trim() || 'New Chat'
    : 'New Chat';

  const messagesQuery = useConversationMessagesQuery(conversationId ?? '');
  const createConversationMutation = useCreateConversationMutation(collectionId);
  const updateConversationMutation = useUpdateConversationMutation(collectionId);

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
  const [historyOpen, setHistoryOpen] = useState(false);
  const [newConversationError, setNewConversationError] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const citationTriggerRef = useRef<HTMLElement | null>(null);
  const isSubmittingRef = useRef(false);
  const messagesContainerRef = useRef<HTMLDivElement | null>(null);
  const questionInputRef = useRef<HTMLTextAreaElement | null>(null);
  const shouldStickToBottomRef = useRef(true);

  const handleOpenCitation = useCallback((citation: CitationItem, trigger: HTMLElement) => {
    citationTriggerRef.current = trigger;
    setActiveCitation(citation);
  }, []);

  const handleCloseCitation = useCallback(() => {
    setActiveCitation(null);
    const trigger = citationTriggerRef.current;
    if (trigger?.isConnected) {
      window.setTimeout(() => {
        if (trigger.isConnected) {
          trigger.focus({ preventScroll: true });
        }
      }, 0);
    }
  }, []);

  const persistedMessages: ChatMessageItem[] = useMemo(
    () => messagesQuery.data?.items ?? [],
    [messagesQuery.data?.items],
  );

  // Clear citation inspector when switching conversations
  useEffect(() => {
    setActiveCitation(null);
    citationTriggerRef.current = null;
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

  useLayoutEffect(() => {
    const input = questionInputRef.current;
    if (!input) {
      return;
    }

    input.style.height = 'auto';
    const maxHeight = 128;
    const nextHeight = Math.min(input.scrollHeight, maxHeight);
    input.style.height = `${String(Math.max(44, nextHeight))}px`;
    input.style.overflowY = input.scrollHeight > maxHeight ? 'auto' : 'hidden';
  }, [questionInput]);

  const handleScroll = () => {
    const container = messagesContainerRef.current;
    if (!container) {
      return;
    }
    const distanceFromBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight;
    shouldStickToBottomRef.current = distanceFromBottom < 96;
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

  const handleStopGeneration = () => {
    abortControllerRef.current?.abort();
  };

  const handleCreateConversation = async () => {
    setNewConversationError(null);
    const defaultModel = models.find((item) => item.is_default) ?? models.at(0);
    try {
      const created = await createConversationMutation.mutateAsync({
        provider: defaultModel?.provider ?? 'groq',
        model: defaultModel?.model ?? 'openai/gpt-oss-120b',
        selected_document_ids: [],
      });
      setHistoryOpen(false);
      void navigate(`/collections/${collectionId}/chat/${created.id}`);
    } catch (error) {
      setNewConversationError(
        error instanceof ApiError ? error.message : 'Unable to start a conversation right now.',
      );
    }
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
        <Link to="/#collections">
          <Button variant="ghost" size="sm">
            <ArrowLeft className="h-4 w-4" />
            Collections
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
  const selectedModelInfo = models.find(
    (item) => item.provider === selectedProvider && item.model === selectedModel,
  );
  const alternativeModel = models.find(
    (item) => item.configured && item.provider !== selectedProvider,
  );
  const canAsk = completedDocs.length > 0 && !streamingDraft;
  const isSelectedProviderConfigured =
    models.length === 0 ||
    Boolean(models.find((m) => m.provider === selectedProvider && m.configured));

  return (
    <div
      className={`mx-auto -mt-2 flex h-[calc(100dvh-5rem)] min-h-0 w-full flex-col gap-2 sm:-mt-2 sm:h-[calc(100dvh-6rem)] lg:-mt-3 lg:h-[calc(100dvh-6.75rem)] ${
        activeCitation ? 'max-w-[1260px]' : 'max-w-[920px]'
      }`}
    >
      <CollectionWorkspaceHeader
        collection={collection}
        activeTab="conversations"
        compact
        heading={chatHeading}
        headingLoading={isTitleLoading}
        showCollectionInBreadcrumb
        actions={
          <>
            <Link to={`/collections/${collection.id}/conversations`}>
              <Button
                variant="outline"
                size="sm"
                aria-label="Back to conversations"
                className="px-2 min-[480px]:px-3"
              >
                <ArrowLeft aria-hidden="true" className="h-3.5 w-3.5" />
                <span className="hidden min-[480px]:inline">Back to conversations</span>
                <span className="min-[480px]:hidden">Conversations</span>
              </Button>
            </Link>
            <Button
              type="button"
              variant="outline"
              size="sm"
              aria-expanded={historyOpen}
              aria-controls="chat-history-dialog"
              aria-label="History"
              data-testid="chat-history-button"
              className="px-2 min-[480px]:px-3"
              onClick={() => {
                setHistoryOpen(true);
              }}
            >
              <History aria-hidden="true" className="h-3.5 w-3.5" />
              <span className="hidden min-[480px]:inline">History</span>
            </Button>
            <Button
              type="button"
              size="sm"
              disabled={createConversationMutation.isPending}
              aria-label="New chat"
              data-testid="new-conversation-button"
              className="px-2 min-[480px]:px-3"
              onClick={() => {
                void handleCreateConversation();
              }}
            >
              <MessageSquarePlus aria-hidden="true" className="h-3.5 w-3.5" />
              <span className="hidden min-[480px]:inline">New chat</span>
            </Button>
          </>
        }
      />

      {newConversationError ? (
        <p
          role="alert"
          className="shrink-0 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-sm text-danger"
        >
          {newConversationError}
        </p>
      ) : null}

      <section
        aria-label="Chat settings"
        data-testid="chat-settings"
        className="shrink-0 border-y border-border/70 py-1.5"
      >
        <div className="flex min-w-0 flex-wrap items-center gap-2">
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
        <p className="mt-0.5 flex flex-wrap items-center gap-x-2 text-[11px] leading-4 text-muted-foreground">
          {selectedModelInfo ? (
            <span id="chat-model-help">{selectedModelInfo.description}</span>
          ) : null}
          <span>
            Retrieved excerpts are sent to the selected cloud provider for answer generation.
          </span>
        </p>
      </section>

      <div className="flex min-h-0 flex-1 flex-col justify-center gap-2 min-[1440px]:flex-row">
        <div className="flex min-h-0 w-full min-w-0 max-w-[900px] flex-1 flex-col rounded-xl border border-border bg-card">
          {/* Messages feed */}
          <div
            ref={messagesContainerRef}
            onScroll={handleScroll}
            data-testid="chat-transcript"
            className="min-h-0 flex-1 overflow-y-auto overscroll-contain p-3 sm:p-5"
          >
            <div className="mx-auto w-full max-w-[840px] space-y-4">
              {completedDocs.length === 0 && !documentsQuery.isPending ? (
                <div
                  data-testid="no-completed-documents-state"
                  className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border bg-muted/30 px-6 py-10 text-center"
                >
                  <FileWarning className="h-9 w-9 text-warning" />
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
                          <div
                            role="group"
                            aria-label="Your message"
                            className="max-w-[88%] break-words rounded-2xl rounded-br-md bg-accent px-4 py-3 text-sm leading-6 text-accent-foreground shadow-xs sm:max-w-[75%]"
                          >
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
                        <div className="w-full min-w-0 space-y-3 rounded-2xl rounded-tl-md border border-border bg-background p-4 shadow-xs sm:p-5">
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
                                    <Check className="h-3.5 w-3.5 text-success" />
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
                              onSelectCitation={handleOpenCitation}
                            />
                          ) : msg.status === 'failed' ? (
                            <p className="text-xs text-danger">
                              Response generation failed ({msg.error_code ?? 'ERROR'}).
                            </p>
                          ) : null}

                          {hasCitations ? (
                            <div className="flex flex-wrap gap-1.5 border-t border-border pt-2.5">
                              {msg.citations.map((cit) => (
                                <button
                                  key={`${msg.id}-cit-${String(cit.citation_id)}`}
                                  type="button"
                                  aria-label={`Inspect citation ${String(cit.citation_id)}: ${cit.document_name}${cit.file_type === 'pdf' && cit.page_number !== null ? `, page ${String(cit.page_number)}` : ''}`}
                                  onClick={(event) => {
                                    handleOpenCitation(cit, event.currentTarget);
                                  }}
                                  data-testid={`source-chip-${String(cit.citation_id)}`}
                                  className="inline-flex min-h-8 max-w-full flex-wrap items-center gap-1 rounded-md border border-primary/20 bg-primary/5 px-2.5 py-1 text-[11px] font-medium text-foreground transition-colors hover:border-primary/40 hover:bg-primary/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring cursor-pointer"
                                >
                                  <span className="font-semibold text-primary">
                                    [{cit.citation_id}]
                                  </span>
                                  <span className="min-w-0 [overflow-wrap:anywhere]">
                                    {cit.document_name}
                                  </span>
                                  {cit.file_type === 'pdf' && cit.page_number !== null ? (
                                    <span className="text-muted-foreground">
                                      p.{cit.page_number}
                                    </span>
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
                        <div
                          role="group"
                          aria-label="Your message"
                          className="max-w-[88%] break-words rounded-2xl rounded-br-md bg-accent px-4 py-3 text-sm leading-6 text-accent-foreground shadow-xs sm:max-w-[75%]"
                        >
                          <p className="whitespace-pre-wrap">{streamingDraft.userContent}</p>
                        </div>
                      </div>
                      <div className="flex justify-start" data-testid="streaming-assistant-bubble">
                        <div className="w-full min-w-0 space-y-3 rounded-2xl rounded-tl-md border border-primary/30 bg-background p-4 shadow-xs sm:p-5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <Badge variant="secondary">
                              {modelDisplayLabel(
                                streamingDraft.provider,
                                streamingDraft.model,
                                models,
                              )}
                            </Badge>
                            <span
                              data-testid="streaming-status-indicator"
                              role="status"
                              aria-live="polite"
                              className="inline-flex items-center gap-1.5 text-xs text-muted-foreground"
                            >
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              {stageLabel(streamingDraft.stage)}
                            </span>
                          </div>
                          {streamingDraft.assistantContent ? (
                            <MarkdownAnswer
                              content={streamingDraft.assistantContent}
                              citations={streamingDraft.citations}
                              onSelectCitation={handleOpenCitation}
                            />
                          ) : null}
                        </div>
                      </div>
                    </>
                  ) : null}
                </>
              )}
            </div>
          </div>

          {retrievalNotice ? (
            <div
              role="status"
              data-testid="degraded-retrieval-notice"
              className="mx-4 mb-2 flex items-center justify-between gap-2 rounded-lg border border-warning/30 bg-warning/10 px-3 py-2 text-xs text-warning"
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
              className="mx-4 mb-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-xs text-danger"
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
            className="relative z-10 shrink-0 border-t border-border bg-card p-2.5 pb-[max(0.625rem,env(safe-area-inset-bottom))] sm:p-3"
          >
            <div className="mx-auto w-full max-w-[840px]">
              <div className="flex items-end gap-2">
                <Textarea
                  ref={questionInputRef}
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
                  rows={1}
                  aria-label="Ask a question"
                  aria-describedby="chat-input-help"
                  data-testid="chat-question-input"
                  className="min-h-11! h-11 max-h-32 resize-none overflow-y-auto py-2.5"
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
              <p id="chat-input-help" className="mt-1.5 text-[11px] text-muted-foreground">
                Enter to send · Shift+Enter for a new line
              </p>
            </div>
          </form>
        </div>

        {activeCitation ? (
          <>
            <button
              type="button"
              aria-label="Close citation source drawer"
              className="fixed inset-0 z-40 bg-black/35 min-[1440px]:hidden"
              onClick={() => {
                handleCloseCitation();
              }}
            />
            <CitationPanel citation={activeCitation} onClose={handleCloseCitation} />
          </>
        ) : null}
      </div>

      <Dialog
        id="chat-history-dialog"
        open={historyOpen}
        onClose={() => {
          setHistoryOpen(false);
        }}
        title="Conversation history"
        description={`Conversations in ${collection.name}.`}
        containerClassName="items-end p-0 sm:items-center sm:p-4"
        contentClassName="max-h-[min(85dvh,48rem)] rounded-t-2xl rounded-b-none pb-[max(1.25rem,env(safe-area-inset-bottom))] sm:rounded-[var(--radius-card)]"
      >
        {conversationsQuery.isPending ? (
          <div className="space-y-2" aria-label="Loading conversation history">
            {[0, 1, 2].map((item) => (
              <div
                key={item}
                className="h-14 animate-pulse rounded-lg bg-muted motion-reduce:animate-none"
              />
            ))}
          </div>
        ) : conversationsQuery.isError ? (
          <div className="space-y-3">
            <p role="alert" className="text-sm text-danger">
              {conversationsQuery.error instanceof ApiError
                ? conversationsQuery.error.message
                : 'Failed to load conversations.'}
            </p>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => {
                void conversationsQuery.refetch();
              }}
            >
              Retry
            </Button>
          </div>
        ) : conversations.length === 0 ? (
          <p className="rounded-lg border border-dashed border-border px-4 py-8 text-center text-sm text-muted-foreground">
            No conversations yet. Use New chat to start a conversation.
          </p>
        ) : (
          <ul className="divide-y divide-border" aria-label="Collection conversation history">
            {conversations.map((conversation) => {
              const provider = conversation.provider === 'groq' ? 'Groq' : 'Gemini';
              const messageCount = `${String(conversation.message_count)} ${
                conversation.message_count === 1 ? 'message' : 'messages'
              }`;
              return (
                <li key={conversation.id} className="min-w-0">
                  <Link
                    to={`/collections/${collection.id}/chat/${conversation.id}`}
                    onClick={() => {
                      setHistoryOpen(false);
                    }}
                    aria-current={conversation.id === conversationId ? 'page' : undefined}
                    title={conversation.title}
                    className="flex min-h-14 min-w-0 flex-col justify-center gap-1 rounded-md px-3 py-2 text-sm hover:bg-accent/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:flex-row sm:items-center sm:justify-between"
                  >
                    <span className="min-w-0 break-words font-medium text-foreground">
                      {conversation.title}
                    </span>
                    <span className="shrink-0 text-xs text-muted-foreground">
                      {provider} · {messageCount}
                    </span>
                  </Link>
                </li>
              );
            })}
          </ul>
        )}
      </Dialog>
    </div>
  );
}
