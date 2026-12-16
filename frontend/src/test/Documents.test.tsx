import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { setupServer } from 'msw/node';
import { MemoryRouter } from 'react-router-dom';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';

import { AppRoutes } from '@/App';
import { AuthProvider } from '@/context/AuthContext';
import { authSession } from '@/context/authSession';
import { ThemeProvider } from '@/hooks/useTheme';
import type { User } from '@/types/auth';
import type { Collection } from '@/types/collection';
import type { DocumentItem } from '@/types/document';

const API_BASE = 'http://localhost:8000/api/v1';

const mockUser: User = {
  id: 'user-1',
  email: 'ada@example.com',
  full_name: 'Ada Lovelace',
  is_active: true,
  created_at: '2026-12-14T10:00:00Z',
  updated_at: '2026-12-14T10:00:00Z',
};

const mockCollection: Collection = {
  id: 'col-1',
  user_id: 'user-1',
  name: 'RAG Architecture',
  description: 'Ingestion & retrieval papers.',
  document_count: 0,
  created_at: '2026-12-14T10:00:00Z',
  updated_at: '2026-12-14T11:00:00Z',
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
  created_at: '2026-12-14T12:00:00Z',
  updated_at: '2026-12-14T12:00:00Z',
  processing_started_at: null,
  processing_completed_at: null,
};

let documentsStore: DocumentItem[] = [];
let collectionDocCount = 0;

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

  http.get(`${API_BASE}/collections/col-1/conversations`, () =>
    HttpResponse.json({
      items: [],
      pagination: {
        page: 1,
        page_size: 50,
        total: 0,
        total_pages: 0,
        has_next: false,
        has_prev: false,
      },
    }),
  ),

  http.get(`${API_BASE}/llm/models`, () => HttpResponse.json([])),

  http.get(`${API_BASE}/collections/col-1`, () =>
    HttpResponse.json({ ...mockCollection, document_count: collectionDocCount }),
  ),

  http.get(`${API_BASE}/collections/col-1/documents`, ({ request }) => {
    const url = new URL(request.url);
    const statusFilter = url.searchParams.get('status');
    const filtered = statusFilter
      ? documentsStore.filter((d) => d.status === statusFilter)
      : documentsStore;

    return HttpResponse.json({
      items: filtered,
      pagination: {
        page: 1,
        page_size: 10,
        total: filtered.length,
        total_pages: filtered.length > 0 ? 1 : 0,
        has_next: false,
        has_prev: false,
      },
    });
  }),

  http.post(`${API_BASE}/collections/col-1/documents`, () => {
    const acceptedDoc: DocumentItem = {
      ...baseDocConfig,
      id: 'doc-uploaded-1',
      original_filename: 'paper.pdf',
      file_extension: '.pdf',
      mime_type: 'application/pdf',
      file_size_bytes: 20480,
      checksum_sha256: 'abc123',
      page_count: null,
      chunk_count: 0,
      status: 'queued',
      error_code: null,
      error_message: null,
    };
    documentsStore = [acceptedDoc, ...documentsStore];
    collectionDocCount = documentsStore.length;

    return HttpResponse.json(
      {
        accepted: [acceptedDoc],
        rejected: [
          {
            filename: 'bad.exe',
            code: 'UNSUPPORTED_FILE_TYPE',
            message: 'Only .pdf, .docx, .txt, and .md files are supported.',
          },
        ],
      },
      { status: 202 },
    );
  }),

  http.post(`${API_BASE}/documents/:docId/reprocess`, ({ params }) => {
    const target = documentsStore.find((d) => d.id === params.docId);
    if (!target) {
      return HttpResponse.json(
        { error: { code: 'DOCUMENT_NOT_FOUND', message: 'Document not found.', request_id: '1' } },
        { status: 404 },
      );
    }
    const updated: DocumentItem = {
      ...target,
      status: 'queued',
      chunk_count: 0,
      error_code: null,
      error_message: null,
    };
    documentsStore = documentsStore.map((d) => (d.id === params.docId ? updated : d));
    return HttpResponse.json(
      {
        document: updated,
        job: {
          id: 'job-2',
          document_id: updated.id,
          status: 'queued',
          attempt: 1,
          max_attempts: 3,
        },
      },
      { status: 202 },
    );
  }),

  http.delete(`${API_BASE}/documents/:docId`, ({ params }) => {
    documentsStore = documentsStore.filter((d) => d.id !== params.docId);
    collectionDocCount = documentsStore.length;
    return new HttpResponse(null, { status: 204 });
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

function renderCollectionDetail() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <ThemeProvider>
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={['/collections/col-1']}>
          <AuthProvider>
            <AppRoutes />
          </AuthProvider>
        </MemoryRouter>
      </QueryClientProvider>
    </ThemeProvider>,
  );
}

describe('ADIGO Phase 3 Document Upload & Ingestion UI', () => {
  beforeEach(() => {
    window.localStorage.clear();
    authSession.resetForTests();
    documentsStore = [];
    collectionDocCount = 0;
  });

  it('uploads mixed batch of files and renders accepted + rejected summary', async () => {
    const user = userEvent.setup();
    renderCollectionDetail();
    const mainContent = within(await screen.findByRole('main'));

    await waitFor(() => {
      expect(mainContent.getByRole('heading', { name: 'RAG Architecture' })).toBeInTheDocument();
    });
    expect(await screen.findByText(/no documents uploaded yet/i)).toBeInTheDocument();

    const fileInput = screen.getByTestId('document-file-input');
    const validFile = new File(['%PDF-1.4 content'], 'paper.pdf', { type: 'application/pdf' });
    const badFile = new File(['MZ'], 'bad.exe', { type: 'application/octet-stream' });

    await user.upload(fileInput, [validFile, badFile]);

    const summary = await screen.findByTestId('upload-batch-summary');
    expect(summary).toHaveTextContent('1 document queued for ingestion.');
    expect(summary).toHaveTextContent('bad.exe');
    expect(summary).toHaveTextContent('UNSUPPORTED_FILE_TYPE');

    expect(await screen.findByText('paper.pdf')).toBeInTheDocument();
    expect(screen.getByTestId('document-row-doc-uploaded-1')).toHaveTextContent('Queued');
  });

  it('renders completed and failed document details, supports reprocess and delete', async () => {
    const user = userEvent.setup();
    documentsStore = [
      {
        ...baseDocConfig,
        id: 'doc-completed',
        original_filename: 'guide.md',
        file_extension: '.md',
        mime_type: 'text/markdown',
        file_size_bytes: 4096,
        checksum_sha256: 'hash1',
        page_count: null,
        chunk_count: 8,
        status: 'completed',
        error_code: null,
        error_message: null,
      },
      {
        ...baseDocConfig,
        id: 'doc-failed',
        original_filename: 'scan.pdf',
        file_extension: '.pdf',
        mime_type: 'application/pdf',
        file_size_bytes: 120000,
        checksum_sha256: 'hash2',
        page_count: 5,
        chunk_count: 0,
        status: 'failed',
        error_code: 'OCR_REQUIRED',
        error_message: 'No extractable text was found in this PDF.',
      },
      {
        ...baseDocConfig,
        id: 'doc-page-metadata',
        original_filename: 'research-record.pdf',
        file_extension: '.pdf',
        mime_type: 'application/pdf',
        file_size_bytes: 300134,
        checksum_sha256: 'hash3',
        page_count: 20,
        chunk_count: 20,
        status: 'completed',
        error_code: null,
        error_message: null,
      },
    ];
    collectionDocCount = 2;

    renderCollectionDetail();

    await waitFor(() => {
      expect(screen.getByText('guide.md')).toBeInTheDocument();
      expect(screen.getByText('scan.pdf')).toBeInTheDocument();
    });

    expect(screen.getByText('8 chunks')).toBeInTheDocument();
    expect(screen.getByText('5 pages')).toBeInTheDocument();
    expect(screen.getByText(/OCR_REQUIRED/)).toBeInTheDocument();
    const metadataRow = screen.getByTestId('document-row-doc-page-metadata');
    expect(metadataRow).toHaveTextContent('293.1 KB');
    expect(metadataRow).toHaveTextContent('20 pages');
    expect(metadataRow).toHaveTextContent('20 chunks');
    expect(metadataRow).toHaveTextContent('Uploaded');
    expect(screen.getByTestId('document-row-doc-completed')).toHaveTextContent(
      'Page count unavailable',
    );

    // Reprocess failed document
    await user.click(screen.getByRole('button', { name: /reprocess scan\.pdf/i }));
    await waitFor(() => {
      expect(screen.getByTestId('document-row-doc-failed')).toHaveTextContent('Queued');
    });

    // Delete completed document with confirmation dialog
    await user.click(screen.getByRole('button', { name: /delete guide\.md/i }));
    expect(screen.getByRole('dialog')).toHaveTextContent('guide.md');
    await user.click(screen.getByRole('button', { name: /^delete document$/i }));

    await waitFor(() => {
      expect(screen.queryByText('guide.md')).not.toBeInTheDocument();
    });
  });
});
