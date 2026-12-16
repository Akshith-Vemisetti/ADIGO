import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { setupServer } from 'msw/node';
import { MemoryRouter } from 'react-router-dom';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

import { AppRoutes } from '@/App';
import { AuthProvider } from '@/context/AuthContext';
import { authSession } from '@/context/authSession';
import { ThemeProvider } from '@/hooks/useTheme';
import type { User } from '@/types/auth';
import type { ChatMessageItem, ConversationItem, LLMModelInfo, LLMProviderId } from '@/types/chat';
import type { Collection } from '@/types/collection';
import type { DocumentItem } from '@/types/document';

const API_BASE = 'http://localhost:8000/api/v1';

const mockUser: User = {
  id: 'user-1',
  email: 'ada@example.com',
  full_name: 'Ada Lovelace',
  is_active: true,
  created_at: '2026-12-15T10:00:00Z',
  updated_at: '2026-12-15T10:00:00Z',
};

const mockCollection: Collection = {
  id: 'col-1',
  user_id: 'user-1',
  name: 'Phase 4 Research',
  description: 'Grounded Q&A docs',
  document_count: 2,
  created_at: '2026-12-15T10:00:00Z',
  updated_at: '2026-12-15T10:00:00Z',
};

const baseDocConfig = {
  user_id: 'user-1',
  collection_id: 'col-1',
  embedding_provider: 'fastembed',
  dense_embedding_model: 'BAAI/bge-small-en-v1.5',
  sparse_embedding_model: 'Qdrant/bm25',
  embedding_dimensions: 384,
  chunking_config: {
    chunk_size_tokens: 400,
    chunk_overlap_tokens: 60,
    min_chunk_tokens: 20,
    model_max_tokens: 512,
  },
  created_at: '2026-12-15T10:00:00Z',
  updated_at: '2026-12-15T10:00:00Z',
  processing_started_at: '2026-12-15T10:00:01Z',
  processing_completed_at: '2026-12-15T10:00:03Z',
};

const completedPdfDoc: DocumentItem = {
  ...baseDocConfig,
  id: 'doc-pdf',
  original_filename: 'architecture.pdf',
  file_extension: '.pdf',
  mime_type: 'application/pdf',
  file_size_bytes: 2048,
  checksum_sha256: 'sha-pdf',
  page_count: 5,
  chunk_count: 4,
  status: 'completed',
  error_code: null,
  error_message: null,
};

const completedMdDoc: DocumentItem = {
  ...baseDocConfig,
  id: 'doc-md',
  original_filename: 'notes.md',
  file_extension: '.md',
  mime_type: 'text/markdown',
  file_size_bytes: 1024,
  checksum_sha256: 'sha-md',
  page_count: null,
  chunk_count: 2,
  status: 'completed',
  error_code: null,
  error_message: null,
};

let modelsStore: LLMModelInfo[] = [];
let docsStore: DocumentItem[] = [];
let conversationsStore: ConversationItem[] = [];
let messagesStore: Record<string, ChatMessageItem[]> = {};
let streamMode: 'success' | 'rate_limit' | 'slow_hang' | 'phase5_stages_degraded' = 'success';
let nextPatchErrorCode: string | null = null;

function sseStreamFromFrames(
  frames: Array<{ event: string; data: unknown }>,
): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const frame of frames) {
        const text = `event: ${frame.event}\ndata: ${JSON.stringify(frame.data)}\n\n`;
        controller.enqueue(encoder.encode(text));
      }
      controller.close();
    },
  });
}

const server = setupServer(
  http.get(`${API_BASE}/health/ready`, () =>
    HttpResponse.json({
      status: 'ready',
      services: { mongodb: 'connected', qdrant: 'connected', redis: 'connected' },
    }),
  ),

  http.post(`${API_BASE}/auth/refresh`, () =>
    HttpResponse.json({
      access_token: 'mock-access-token',
      token_type: 'bearer',
      expires_in: 900,
      user: mockUser,
    }),
  ),

  http.get(`${API_BASE}/collections`, () =>
    HttpResponse.json({
      items: [mockCollection],
      pagination: {
        page: 1,
        page_size: 5,
        total: 1,
        total_pages: 1,
        has_next: false,
        has_prev: false,
      },
    }),
  ),

  http.get(`${API_BASE}/llm/models`, () => HttpResponse.json(modelsStore)),

  http.get(`${API_BASE}/collections/col-1`, () => HttpResponse.json(mockCollection)),

  http.get(`${API_BASE}/collections/col-1/documents`, ({ request }) => {
    const url = new URL(request.url);
    const statusParam = url.searchParams.get('status');
    const items = statusParam ? docsStore.filter((d) => d.status === statusParam) : docsStore;
    return HttpResponse.json({
      items,
      pagination: {
        page: 1,
        page_size: 100,
        total: items.length,
        total_pages: items.length > 0 ? 1 : 0,
        has_next: false,
        has_prev: false,
      },
    });
  }),

  http.get(`${API_BASE}/conversations`, () =>
    HttpResponse.json({
      items: conversationsStore,
      pagination: {
        page: 1,
        page_size: 6,
        total: conversationsStore.length,
        total_pages: conversationsStore.length > 0 ? 1 : 0,
        has_next: false,
        has_prev: false,
      },
    }),
  ),

  http.get(`${API_BASE}/collections/col-1/conversations`, () =>
    HttpResponse.json({
      items: conversationsStore,
      pagination: {
        page: 1,
        page_size: 50,
        total: conversationsStore.length,
        total_pages: conversationsStore.length > 0 ? 1 : 0,
        has_next: false,
        has_prev: false,
      },
    }),
  ),

  http.post(`${API_BASE}/collections/col-1/conversations`, async ({ request }) => {
    const body = (await request.json()) as {
      title?: string;
      provider?: LLMProviderId;
      model?: string;
      selected_document_ids?: string[];
    };
    const created: ConversationItem = {
      id: `conv-${String(conversationsStore.length + 1)}`,
      collection_id: 'col-1',
      title: body.title ?? 'New Chat',
      provider: body.provider ?? 'groq',
      model: body.model ?? 'openai/gpt-oss-120b',
      selected_document_ids: body.selected_document_ids ?? [],
      message_count: 0,
      last_message_at: null,
      created_at: '2026-12-15T10:00:00Z',
      updated_at: '2026-12-15T10:00:00Z',
    };
    conversationsStore = [created, ...conversationsStore];
    messagesStore[created.id] = [];
    return HttpResponse.json(created, { status: 201 });
  }),

  http.get(`${API_BASE}/conversations/:id`, ({ params }) => {
    const found = conversationsStore.find((c) => c.id === params.id);
    if (!found) {
      return HttpResponse.json(
        { error: { code: 'CONVERSATION_NOT_FOUND', message: 'Not found', request_id: 'r1' } },
        { status: 404 },
      );
    }
    return HttpResponse.json(found);
  }),

  http.patch(`${API_BASE}/conversations/:id`, async ({ params, request }) => {
    if (nextPatchErrorCode === 'INVALID_MODEL_SELECTION') {
      nextPatchErrorCode = null;
      return HttpResponse.json(
        {
          error: {
            code: 'INVALID_MODEL_SELECTION',
            message: 'The selected provider and model combination is not supported.',
            request_id: 'r-invalid-model',
          },
        },
        { status: 422 },
      );
    }
    const body = (await request.json()) as Partial<ConversationItem>;
    const idx = conversationsStore.findIndex((c) => c.id === params.id);
    if (idx === -1) {
      return HttpResponse.json(
        { error: { code: 'CONVERSATION_NOT_FOUND', message: 'Not found', request_id: 'r2' } },
        { status: 404 },
      );
    }
    const updated: ConversationItem = {
      ...conversationsStore[idx],
      ...body,
      updated_at: '2026-12-15T10:05:00Z',
    };
    conversationsStore[idx] = updated;
    return HttpResponse.json(updated);
  }),

  http.delete(`${API_BASE}/conversations/:id`, ({ params }) => {
    conversationsStore = conversationsStore.filter((c) => c.id !== params.id);
    return new HttpResponse(null, { status: 204 });
  }),

  http.get(`${API_BASE}/conversations/:id/messages`, ({ params }) => {
    const items = messagesStore[String(params.id)] ?? [];
    return HttpResponse.json({
      items,
      pagination: {
        page: 1,
        page_size: 100,
        total: items.length,
        total_pages: items.length > 0 ? 1 : 0,
        has_next: false,
        has_prev: false,
      },
    });
  }),

  http.post(`${API_BASE}/conversations/:id/messages/stream`, async ({ params, request }) => {
    const convId = String(params.id);
    const conv = conversationsStore.find((c) => c.id === convId);
    const body = (await request.json()) as { content: string; client_message_id: string };
    const provider = conv?.provider ?? 'groq';
    const model = conv?.model ?? 'openai/gpt-oss-120b';

    if (streamMode === 'rate_limit') {
      return new HttpResponse(
        sseStreamFromFrames([
          { event: 'status', data: { stage: 'retrieving' } },
          { event: 'status', data: { stage: 'generating', provider, model } },
          {
            event: 'error',
            data: {
              code: 'PROVIDER_RATE_LIMITED',
              message: 'Groq rate limit reached. Please wait briefly or switch to the other model.',
              request_id: 'req-rl-1',
            },
          },
        ]),
        { headers: { 'Content-Type': 'text/event-stream' } },
      );
    }

    if (streamMode === 'slow_hang') {
      const encoder = new TextEncoder();
      const slowStream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode('event: status\ndata: {"stage":"retrieving"}\n\n'));
          controller.enqueue(
            encoder.encode(
              `event: status\ndata: ${JSON.stringify({ stage: 'generating', provider, model })}\n\n`,
            ),
          );
          controller.enqueue(
            encoder.encode('event: token\ndata: {"content":"Provisional partial "}\n\n'),
          );
        },
      });
      return new HttpResponse(slowStream, {
        headers: { 'Content-Type': 'text/event-stream' },
      });
    }

    const citations = [
      {
        citation_id: 1,
        document_id: 'doc-pdf',
        document_name: 'architecture.pdf',
        chunk_id: 'chunk-pdf',
        page_number: 4,
        section: null,
        excerpt: 'Qdrant stores 384-dimensional BGE dense vectors.',
        file_type: 'pdf',
        source_deleted: false,
      },
      {
        citation_id: 2,
        document_id: 'doc-md',
        document_name: 'notes.md',
        chunk_id: 'chunk-md',
        page_number: null,
        section: 'Worker Queue',
        excerpt: 'ARQ workers ingest files asynchronously via Redis.',
        file_type: 'md',
        source_deleted: false,
      },
    ];

    const canonicalAnswer = 'ADIGO stores dense vectors in Qdrant [1] and runs ARQ workers [2].';

    const existing = messagesStore[convId] ?? [];
    messagesStore[convId] = [
      ...existing,
      {
        id: `u-${String(existing.length + 1)}`,
        conversation_id: convId,
        role: 'user',
        content: body.content,
        status: 'completed',
        provider: null,
        model: null,
        client_message_id: body.client_message_id,
        citations: [],
        token_usage: null,
        latency_ms: null,
        error_code: null,
        created_at: '2026-12-15T10:01:00Z',
        completed_at: '2026-12-15T10:01:00Z',
      },
      {
        id: `a-${String(existing.length + 2)}`,
        conversation_id: convId,
        role: 'assistant',
        content: canonicalAnswer,
        status: 'completed',
        provider,
        model,
        client_message_id: null,
        citations,
        token_usage: { input_tokens: 45, output_tokens: 18, total_tokens: 63 },
        latency_ms: 210,
        error_code: null,
        created_at: '2026-12-15T10:01:01Z',
        completed_at: '2026-12-15T10:01:02Z',
      },
    ];
    if (conv) {
      conv.title = body.content.slice(0, 40);
      conv.message_count = messagesStore[convId].length;
    }

    if (streamMode === 'phase5_stages_degraded') {
      const encoder = new TextEncoder();
      const stageFrames: Array<{ event: string; data: unknown }> = [
        { event: 'status', data: { stage: 'understanding_question' } },
        { event: 'status', data: { stage: 'rewriting_query' } },
        { event: 'status', data: { stage: 'searching_documents' } },
        { event: 'status', data: { stage: 'fusing_results' } },
        { event: 'status', data: { stage: 'reranking_evidence' } },
        { event: 'status', data: { stage: 'diversifying_results' } },
        { event: 'status', data: { stage: 'grading_evidence' } },
        { event: 'status', data: { stage: 'refining_search' } },
        { event: 'status', data: { stage: 'generating_answer', provider, model } },
        { event: 'status', data: { stage: 'verifying_answer' } },
        { event: 'status', data: { stage: 'revising_answer' } },
        { event: 'token', data: { content: 'RRF and MMR selected diverse sources [1].' } },
        {
          event: 'done',
          data: {
            message_id: 'a-p5-1',
            user_message_id: 'u-p5-1',
            content: 'RRF and MMR selected diverse sources [1].',
            provider,
            model,
            citations: [
              {
                citation_id: 1,
                document_id: 'doc-pdf',
                document_name: 'architecture.pdf',
                chunk_id: 'chunk-pdf',
                page_number: 4,
                section: null,
                excerpt: 'Qdrant stores 384-dimensional BGE dense vectors.',
                file_type: 'pdf',
                source_deleted: false,
              },
            ],
            token_usage: { input_tokens: 40, output_tokens: 14, total_tokens: 54 },
            latency_ms: 190,
            insufficient_evidence: false,
            degraded: true,
          },
        },
      ];
      messagesStore[convId] = [
        ...(messagesStore[convId] ?? []),
        {
          id: 'u-p5-1',
          conversation_id: convId,
          role: 'user',
          content: body.content,
          status: 'completed',
          provider: null,
          model: null,
          client_message_id: body.client_message_id,
          citations: [],
          token_usage: null,
          latency_ms: null,
          error_code: null,
          created_at: '2026-12-15T10:01:00Z',
          completed_at: '2026-12-15T10:01:00Z',
        },
        {
          id: 'a-p5-1',
          conversation_id: convId,
          role: 'assistant',
          content: 'RRF and MMR selected diverse sources [1].',
          status: 'completed',
          provider,
          model,
          client_message_id: null,
          citations: [
            {
              citation_id: 1,
              document_id: 'doc-pdf',
              document_name: 'architecture.pdf',
              chunk_id: 'chunk-pdf',
              page_number: 4,
              section: null,
              excerpt: 'Qdrant stores 384-dimensional BGE dense vectors.',
              file_type: 'pdf',
              source_deleted: false,
            },
          ],
          token_usage: { input_tokens: 40, output_tokens: 14, total_tokens: 54 },
          latency_ms: 190,
          error_code: null,
          created_at: '2026-12-15T10:01:01Z',
          completed_at: '2026-12-15T10:01:02Z',
        },
      ];
      const stagedStream = new ReadableStream<Uint8Array>({
        async start(controller) {
          for (const frame of stageFrames) {
            const chunk = `event: ${frame.event}\ndata: ${JSON.stringify(frame.data)}\n\n`;
            controller.enqueue(encoder.encode(chunk));
            await new Promise((resolve) => setTimeout(resolve, 25));
          }
          controller.close();
        },
      });
      return new HttpResponse(stagedStream, {
        headers: { 'Content-Type': 'text/event-stream' },
      });
    }

    return new HttpResponse(
      sseStreamFromFrames([
        { event: 'status', data: { stage: 'understanding_question' } },
        { event: 'status', data: { stage: 'searching_documents' } },
        { event: 'status', data: { stage: 'fusing_results' } },
        { event: 'status', data: { stage: 'diversifying_results' } },
        { event: 'status', data: { stage: 'generating_answer', provider, model } },
        { event: 'token', data: { content: 'Provisional text [99] ' } },
        { event: 'citations', data: { citations } },
        {
          event: 'done',
          data: {
            message_id: `a-${String(existing.length + 2)}`,
            user_message_id: `u-${String(existing.length + 1)}`,
            content: canonicalAnswer,
            provider,
            model,
            citations,
            token_usage: { input_tokens: 45, output_tokens: 18, total_tokens: 63 },
            latency_ms: 210,
            insufficient_evidence: false,
          },
        },
      ]),
      { headers: { 'Content-Type': 'text/event-stream' } },
    );
  }),
);

beforeAll(() => {
  server.listen({ onUnhandledRequest: 'error' });
});
afterEach(() => {
  server.resetHandlers();
});
afterAll(() => {
  server.close();
});

function renderAt(route: string) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <ThemeProvider>
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={[route]}>
          <AuthProvider>
            <AppRoutes />
          </AuthProvider>
        </MemoryRouter>
      </QueryClientProvider>
    </ThemeProvider>,
  );
}

describe('ADIGO Phase 4 Grounded RAG Chat UI', () => {
  beforeEach(() => {
    authSession.resetForTests();
    streamMode = 'success';
    nextPatchErrorCode = null;
    modelsStore = [
      {
        provider: 'groq',
        provider_name: 'Groq',
        model: 'openai/gpt-oss-120b',
        display_name: 'GPT-OSS 120B',
        description: 'Fast, strong general answer generation',
        configured: true,
        is_default: true,
        processing: 'cloud',
      },
      {
        provider: 'gemini',
        provider_name: 'Google Gemini',
        model: 'gemini-3.5-flash-lite',
        display_name: 'Gemini 3.5 Flash-Lite',
        description: 'Efficient alternative model',
        configured: true,
        is_default: false,
        processing: 'cloud',
      },
    ];
    docsStore = [completedPdfDoc, completedMdDoc];
    conversationsStore = [
      {
        id: 'conv-1',
        collection_id: 'col-1',
        title: 'Initial Thread',
        provider: 'groq',
        model: 'openai/gpt-oss-120b',
        selected_document_ids: [],
        message_count: 0,
        last_message_at: null,
        created_at: '2026-12-15T10:00:00Z',
        updated_at: '2026-12-15T10:00:00Z',
      },
    ];
    messagesStore = { 'conv-1': [] };
  });

  it('keeps Collections and Conversations selected in the shared collection workspace', async () => {
    renderAt('/collections/col-1/chat/conv-1');

    await screen.findByTestId('model-selector');
    const workspaceNavigation = screen.getByRole('navigation', { name: 'Primary navigation' });
    expect(within(workspaceNavigation).getByRole('link', { name: 'Collections' })).toHaveAttribute(
      'aria-current',
      'location',
    );
    expect(within(workspaceNavigation).getByRole('link', { name: 'Home' })).not.toHaveAttribute(
      'aria-current',
    );

    const collectionNavigation = screen.getByRole('navigation', { name: 'Collection tabs' });
    expect(
      within(collectionNavigation).getByRole('link', { name: 'Conversations' }),
    ).toHaveAttribute('aria-current', 'page');
    expect(
      within(collectionNavigation).getByRole('link', { name: 'Documents' }),
    ).not.toHaveAttribute('aria-current');
  });

  it('displays both approved models with Groq default, disables unconfigured option, and streams citations cleanly', async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });

    modelsStore[1] = { ...modelsStore[1], configured: false };
    renderAt('/collections/col-1/chat/conv-1');

    const selector = await screen.findByTestId<HTMLSelectElement>('model-selector');
    const settings = screen.getByRole('region', { name: 'Chat settings' });
    expect(within(settings).getByRole('group', { name: 'Documents' })).toBeInTheDocument();
    expect(within(settings).getByRole('group', { name: 'Model' })).toBeInTheDocument();
    expect(within(settings).getByText(/Retrieved excerpts are sent/)).toBeInTheDocument();
    expect(screen.getByTestId('chat-transcript')).toBeInTheDocument();
    expect(screen.getByTestId('document-filter-button')).toHaveTextContent(
      'All completed docs (2)',
    );
    expect(selector.value).toBe('groq:openai/gpt-oss-120b');
    const options = Array.from(selector.options);
    expect(options).toHaveLength(2);
    expect(options[0].textContent).toBe('Groq · GPT-OSS 120B');
    expect(options[0].disabled).toBe(false);
    expect(options[1].textContent).toBe('Gemini · Gemini 3.5 Flash-Lite — Not configured');
    expect(options[1].disabled).toBe(true);
    expect(within(settings).getByText('Fast, strong general answer generation')).toBeVisible();

    // Ask question -> streams, replaces provisional [99] with canonical validated answer
    await user.type(screen.getByTestId('chat-question-input'), 'How does ADIGO store vectors?');
    await user.click(screen.getByTestId('send-question-button'));

    await waitFor(() => {
      expect(screen.getByText(/ADIGO stores dense vectors in Qdrant/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/\[99\]/)).not.toBeInTheDocument();

    const questionInput = screen.getByTestId('chat-question-input');
    await user.type(questionInput, 'Keep this draft while I inspect history.');
    const historyTrigger = screen.getByRole('button', { name: 'History' });
    await user.click(historyTrigger);
    expect(screen.getByRole('dialog', { name: 'Conversation history' })).toBeInTheDocument();
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('dialog', { name: 'Conversation history' })).not.toBeInTheDocument();
    expect(historyTrigger).toHaveFocus();
    expect(questionInput).toHaveValue('Keep this draft while I inspect history.');

    // Open PDF citation [1] -> shows Page 4
    const firstCitation = screen.getByTestId('citation-badge-1');
    await user.click(firstCitation);
    expect(screen.getByTestId('citation-source-panel')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /close citation panel/i })).toHaveFocus();
    expect(screen.getByTestId('citation-page-badge')).toHaveTextContent('Page 4');
    expect(screen.getByTestId('citation-excerpt')).toHaveTextContent(
      'Qdrant stores 384-dimensional BGE dense vectors.',
    );
    const citationPanel = screen.getByTestId('citation-source-panel');
    expect(citationPanel).toHaveAttribute('role', 'dialog');
    expect(citationPanel).toHaveAttribute('aria-modal', 'true');
    const originalWidth = window.innerWidth;
    try {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1440 });
      act(() => {
        window.dispatchEvent(new Event('resize'));
      });
      await waitFor(() => {
        expect(citationPanel).toHaveAttribute('role', 'complementary');
        expect(citationPanel).not.toHaveAttribute('aria-modal');
      });
    } finally {
      Object.defineProperty(window, 'innerWidth', {
        configurable: true,
        value: originalWidth,
      });
      act(() => {
        window.dispatchEvent(new Event('resize'));
      });
    }
    const citationFocus = vi.spyOn(firstCitation, 'focus');
    await user.keyboard('{Escape}');
    expect(screen.queryByTestId('citation-source-panel')).not.toBeInTheDocument();
    await waitFor(() => {
      expect(firstCitation).toHaveFocus();
    });
    expect(citationFocus).toHaveBeenCalledWith({ preventScroll: true });
    citationFocus.mockRestore();

    // Open Markdown citation [2] -> shows section without invented page badge
    await user.click(screen.getByTestId('citation-badge-2'));
    expect(screen.queryByTestId('citation-page-badge')).not.toBeInTheDocument();
    expect(screen.getByTestId('citation-section-badge')).toHaveTextContent('Worker Queue');

    // Copy answer
    await user.click(screen.getByRole('button', { name: /Copy answer/i }));
    expect(writeText).toHaveBeenCalledWith(
      'ADIGO stores dense vectors in Qdrant [1] and runs ARQ workers [2].',
    );
  });

  it('supports conversation creation, rename, model switching, document filtering, and deletion', async () => {
    const user = userEvent.setup();
    renderAt('/collections/col-1/chat/conv-1');

    await screen.findByTestId('model-selector');

    // Switch model to Gemini
    await user.selectOptions(screen.getByTestId('model-selector'), 'gemini:gemini-3.5-flash-lite');
    await waitFor(() => {
      expect(screen.getByTestId<HTMLSelectElement>('model-selector').value).toBe(
        'gemini:gemini-3.5-flash-lite',
      );
    });

    // Apply document filter
    await user.click(screen.getByTestId('document-filter-button'));
    await user.click(screen.getByTestId('filter-doc-option-doc-pdf'));
    await user.click(screen.getByTestId('save-document-filter-button'));
    await waitFor(() => {
      expect(screen.getByTestId('document-filter-button')).toHaveTextContent('1 of 2 selected');
    });
    expect(screen.getByTestId('document-filter-button')).toHaveAttribute(
      'aria-label',
      'Filter source documents, 1 of 2 selected',
    );
    expect(screen.getByTestId('document-filter-button')).toHaveClass(/bg-accent/);

    // Create new conversation
    await user.click(screen.getByTestId('new-conversation-button'));
    await waitFor(() => {
      expect(conversationsStore).toHaveLength(2);
    });

    // Rename and delete through the collection's Conversations tab
    await user.click(
      within(screen.getByRole('navigation', { name: 'Collection tabs' })).getByRole('link', {
        name: 'Conversations',
      }),
    );
    await user.click(screen.getByRole('button', { name: 'Actions for Initial Thread' }));
    await user.click(screen.getByRole('button', { name: 'Rename Initial Thread' }));
    const titleInput = screen.getByLabelText('Conversation title');
    await user.clear(titleInput);
    await user.type(titleInput, 'Renamed Thread');
    await user.click(screen.getByRole('button', { name: 'Save title' }));
    await waitFor(() => {
      expect(screen.getByText('Renamed Thread')).toBeInTheDocument();
    });

    // Delete conversation with confirmation
    await user.click(screen.getByRole('button', { name: 'Actions for Renamed Thread' }));
    await user.click(screen.getByRole('button', { name: 'Delete Renamed Thread' }));
    await user.click(screen.getByTestId('confirm-delete-conversation-button'));
    await waitFor(() => {
      expect(screen.queryByText('Renamed Thread')).not.toBeInTheDocument();
    });
  });

  it('handles rate limit errors, invalid model errors, source-deleted citations, stop generation, and empty completed docs', async () => {
    const user = userEvent.setup();
    messagesStore['conv-1'] = [
      {
        id: 'm-user-1',
        conversation_id: 'conv-1',
        role: 'user',
        content: 'Old question',
        status: 'completed',
        provider: null,
        model: null,
        client_message_id: 'old-1',
        citations: [],
        token_usage: null,
        latency_ms: null,
        error_code: null,
        created_at: '2026-12-15T09:00:00Z',
        completed_at: '2026-12-15T09:00:00Z',
      },
      {
        id: 'm-asst-1',
        conversation_id: 'conv-1',
        role: 'assistant',
        content: 'Previous answer referencing deleted doc [1].',
        status: 'completed',
        provider: 'groq',
        model: 'openai/gpt-oss-120b',
        client_message_id: null,
        citations: [
          {
            citation_id: 1,
            document_id: 'deleted-doc',
            document_name: 'removed.pdf',
            chunk_id: 'c-del',
            page_number: 2,
            section: null,
            excerpt: '[Source document deleted]',
            file_type: 'pdf',
            source_deleted: true,
          },
        ],
        token_usage: null,
        latency_ms: 100,
        error_code: null,
        created_at: '2026-12-15T09:00:01Z',
        completed_at: '2026-12-15T09:00:02Z',
      },
    ];

    renderAt('/collections/col-1/chat/conv-1');

    await screen.findByTestId('model-selector');
    expect(screen.getByRole('button', { name: 'History' })).toBeInTheDocument();
    expect(
      within(screen.getByRole('navigation', { name: 'Collection tabs' })).getByRole('link', {
        name: 'Conversations',
      }),
    ).toHaveAttribute('aria-current', 'page');

    // Source-deleted badge in citation inspector
    await user.click(await screen.findByTestId('citation-badge-1'));
    expect(screen.getByTestId('citation-source-deleted')).toBeInTheDocument();
    expect(screen.getByTestId('citation-excerpt')).toHaveTextContent('[Source document deleted]');

    // Rate-limit SSE error shows banner and switch action without automatic fallback
    streamMode = 'rate_limit';
    await user.type(screen.getByTestId('chat-question-input'), 'Trigger rate limit');
    await user.click(screen.getByTestId('send-question-button'));
    expect(await screen.findByTestId('chat-error-banner')).toHaveTextContent(
      'PROVIDER_RATE_LIMITED',
    );
    expect(screen.getByTestId('retry-failed-message-button')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /Switch to Gemini 3.5 Flash-Lite/i }),
    ).toBeInTheDocument();
    // Stop generation mid-stream
    streamMode = 'slow_hang';
    await user.type(screen.getByTestId('chat-question-input'), 'Slow answer');
    await user.click(screen.getByTestId('send-question-button'));
    expect(await screen.findByTestId('stop-generation-button')).toBeInTheDocument();
    await user.click(screen.getByTestId('stop-generation-button'));
    await waitFor(() => {
      expect(screen.queryByTestId('stop-generation-button')).not.toBeInTheDocument();
    });

    // Invalid model error on PATCH
    nextPatchErrorCode = 'INVALID_MODEL_SELECTION';
    await user.selectOptions(screen.getByTestId('model-selector'), 'gemini:gemini-3.5-flash-lite');
    expect(await screen.findByTestId('chat-error-banner')).toHaveTextContent(
      'INVALID_MODEL_SELECTION',
    );
  });

  it('renders Phase 6 corrective status stages, degraded notice, and keeps internal scores hidden', async () => {
    const user = userEvent.setup();
    streamMode = 'phase5_stages_degraded';
    renderAt('/collections/col-1/chat/conv-1');

    await screen.findByTestId('chat-question-input');
    await user.type(screen.getByTestId('chat-question-input'), 'What else did it find?');
    await user.click(screen.getByTestId('send-question-button'));

    const expectedLabels = [
      'Understanding your question…',
      'Rewriting the follow-up…',
      'Searching semantic and keyword matches…',
      'Combining evidence…',
      'Reranking the strongest sources…',
      'Removing duplicate evidence…',
      'Checking document evidence',
      'Looking for missing details',
      'Generating the answer…',
      'Checking answer and citations',
      'Revising the answer',
    ];
    for (const label of expectedLabels) {
      await waitFor(
        () => {
          expect(screen.getByTestId('streaming-status-indicator')).toHaveTextContent(label);
        },
        { timeout: 2000 },
      );
    }

    await waitFor(() => {
      expect(screen.getByTestId('degraded-retrieval-notice')).toHaveTextContent(
        'Some retrieval or verification steps were unavailable',
      );
    });
    expect(document.body.textContent).not.toMatch(/fused_score|reranker_score|standalone_query/);

    await user.click(screen.getByRole('button', { name: /Dismiss/i }));
    expect(screen.queryByTestId('degraded-retrieval-notice')).not.toBeInTheDocument();
  });

  it('disables chat composer when no completed documents exist in collection', async () => {
    docsStore = [];
    renderAt('/collections/col-1/chat/conv-1');

    await screen.findByTestId('model-selector');
    expect(await screen.findByTestId('no-completed-documents-state')).toBeInTheDocument();
    expect(screen.getByTestId('chat-question-input')).toBeDisabled();
    expect(screen.getByTestId('send-question-button')).toBeDisabled();
    expect(screen.getByRole('button', { name: 'New chat' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'History' })).toBeInTheDocument();
  });
});
