import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { setupServer } from 'msw/node';
import { StrictMode } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

import { AppRoutes } from '@/App';
import { apiRequest } from '@/api/client';
import { AuthProvider } from '@/context/AuthContext';
import { authSession } from '@/context/authSession';
import { ThemeProvider } from '@/hooks/useTheme';
import type { User } from '@/types/auth';
import type { Collection } from '@/types/collection';

const API_BASE = 'http://localhost:8000/api/v1';

const mockUser: User = {
  id: 'user-1',
  email: 'ada@example.com',
  full_name: 'Ada Lovelace',
  is_active: true,
  created_at: '2026-12-14T10:00:00Z',
  updated_at: '2026-12-14T10:00:00Z',
};

const initialCollection: Collection = {
  id: 'col-1',
  user_id: 'user-1',
  name: 'Transformer Papers',
  description: 'Attention is all you need and related architectures.',
  document_count: 0,
  created_at: '2026-12-14T10:00:00Z',
  updated_at: '2026-12-14T11:00:00Z',
};

let collectionsStore: Collection[] = [];
let hasActiveSession = false;
let refreshCallCount = 0;

const server = setupServer(
  http.get(`${API_BASE}/health/ready`, () => {
    return HttpResponse.json({
      status: 'ready',
      services: {
        mongodb: 'connected',
        qdrant: 'connected',
        redis: 'connected',
      },
    });
  }),

  http.post(`${API_BASE}/auth/refresh`, () => {
    refreshCallCount += 1;
    if (!hasActiveSession) {
      return HttpResponse.json(
        {
          error: {
            code: 'INVALID_REFRESH_TOKEN',
            message: 'Refresh token is missing.',
            request_id: 'req-refresh-1',
          },
        },
        { status: 401 },
      );
    }
    return HttpResponse.json({
      access_token: `mock-access-token-${String(refreshCallCount)}`,
      token_type: 'bearer',
      expires_in: 900,
      user: mockUser,
    });
  }),

  http.post(`${API_BASE}/auth/register`, async ({ request }) => {
    const body = (await request.json()) as { email: string; full_name: string };
    return HttpResponse.json(
      {
        ...mockUser,
        email: body.email,
        full_name: body.full_name,
      },
      { status: 201 },
    );
  }),

  http.post(`${API_BASE}/auth/login`, async ({ request }) => {
    const body = (await request.json()) as { email: string; password: string };
    if (body.email !== 'ada@example.com' || body.password !== 'correct-password') {
      return HttpResponse.json(
        {
          error: {
            code: 'INVALID_CREDENTIALS',
            message: 'Invalid email or password.',
            request_id: 'req-login-fail',
          },
        },
        { status: 401 },
      );
    }
    hasActiveSession = true;
    return HttpResponse.json({
      access_token: 'mock-access-token-login',
      token_type: 'bearer',
      expires_in: 900,
      user: mockUser,
    });
  }),

  http.post(`${API_BASE}/auth/logout`, () => {
    hasActiveSession = false;
    return HttpResponse.json({ message: 'Logged out successfully.' });
  }),

  http.get(`${API_BASE}/collections`, ({ request }) => {
    const url = new URL(request.url);
    const search = (url.searchParams.get('search') ?? '').toLowerCase();
    const filtered = search
      ? collectionsStore.filter((c) => c.name.toLowerCase().includes(search))
      : collectionsStore;

    return HttpResponse.json({
      items: filtered,
      pagination: {
        page: 1,
        page_size: 9,
        total: filtered.length,
        total_pages: filtered.length > 0 ? 1 : 0,
        has_next: false,
        has_prev: false,
      },
    });
  }),

  http.get(`${API_BASE}/conversations`, () => {
    return HttpResponse.json({
      items: [],
      pagination: {
        page: 1,
        page_size: 6,
        total: 0,
        total_pages: 0,
        has_next: false,
        has_prev: false,
      },
    });
  }),

  http.get(`${API_BASE}/collections/:id/documents`, () => {
    return HttpResponse.json({
      items: [],
      pagination: {
        page: 1,
        page_size: 10,
        total: 0,
        total_pages: 0,
        has_next: false,
        has_prev: false,
      },
    });
  }),

  http.get(`${API_BASE}/collections/:id`, ({ params }) => {
    const found = collectionsStore.find((c) => c.id === params.id);
    if (!found) {
      return HttpResponse.json(
        {
          error: {
            code: 'COLLECTION_NOT_FOUND',
            message: 'Knowledge collection not found.',
            request_id: 'req-col-404',
          },
        },
        { status: 404 },
      );
    }
    return HttpResponse.json(found);
  }),

  http.post(`${API_BASE}/collections`, async ({ request }) => {
    const body = (await request.json()) as { name: string; description?: string | null };
    const created: Collection = {
      id: `col-${String(collectionsStore.length + 1)}`,
      user_id: mockUser.id,
      name: body.name,
      description: body.description ?? null,
      document_count: 0,
      created_at: '2026-12-14T12:00:00Z',
      updated_at: '2026-12-14T12:00:00Z',
    };
    collectionsStore = [created, ...collectionsStore];
    return HttpResponse.json(created, { status: 201 });
  }),

  http.patch(`${API_BASE}/collections/:id`, async ({ params, request }) => {
    const body = (await request.json()) as { name?: string; description?: string | null };
    const target = collectionsStore.find((c) => c.id === params.id);
    if (!target) {
      return HttpResponse.json(
        {
          error: {
            code: 'COLLECTION_NOT_FOUND',
            message: 'Knowledge collection not found.',
            request_id: 'req-col-patch-404',
          },
        },
        { status: 404 },
      );
    }
    const updated: Collection = {
      ...target,
      name: body.name ?? target.name,
      description: body.description !== undefined ? body.description : target.description,
      updated_at: '2026-12-14T13:00:00Z',
    };
    collectionsStore = collectionsStore.map((c) => (c.id === params.id ? updated : c));
    return HttpResponse.json(updated);
  }),

  http.delete(`${API_BASE}/collections/:id`, ({ params }) => {
    collectionsStore = collectionsStore.filter((c) => c.id !== params.id);
    return new HttpResponse(null, { status: 204 });
  }),
);

beforeAll(() => {
  server.listen({ onUnhandledRequest: 'error' });
});

afterEach(() => {
  server.resetHandlers();
  vi.restoreAllMocks();
});

afterAll(() => {
  server.close();
});

function renderApp(initialEntries: string[] = ['/'], useStrictMode = false) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
      },
    },
  });

  const tree = (
    <ThemeProvider>
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={initialEntries}>
          <AuthProvider>
            <AppRoutes />
          </AuthProvider>
        </MemoryRouter>
      </QueryClientProvider>
    </ThemeProvider>
  );

  return render(useStrictMode ? <StrictMode>{tree}</StrictMode> : tree);
}

describe('ADIGO Phase 2 Auth & Collections Frontend', () => {
  beforeEach(() => {
    window.localStorage.clear();
    authSession.resetForTests();
    hasActiveSession = false;
    collectionsStore = [];
    refreshCallCount = 0;
  });

  it('shows session restoration loading screen before redirecting unauthenticated users to login', async () => {
    server.use(
      http.post(`${API_BASE}/auth/refresh`, async () => {
        await new Promise((resolve) => setTimeout(resolve, 40));
        return HttpResponse.json(
          { error: { code: 'INVALID_REFRESH_TOKEN', message: 'Missing', request_id: '1' } },
          { status: 401 },
        );
      }),
    );

    renderApp(['/']);

    expect(screen.getByTestId('session-loading')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /sign in to your account/i })).toBeInTheDocument();
    });
  });

  it('restores session under React StrictMode with only one refresh request and survives reload', async () => {
    hasActiveSession = true;
    collectionsStore = [initialCollection];

    const view = renderApp(['/'], true);

    await waitFor(() => {
      expect(screen.getByText('Transformer Papers')).toBeInTheDocument();
    });
    expect(refreshCallCount).toBe(1);

    // Simulate full page reload: clear in-memory session while refresh cookie remains valid
    view.unmount();
    authSession.resetForTests();
    refreshCallCount = 0;

    renderApp(['/'], true);

    await waitFor(() => {
      expect(screen.getByText('Transformer Papers')).toBeInTheDocument();
    });
    expect(refreshCallCount).toBe(1);
  });

  it('deduplicates concurrent refresh callers and concurrent 401 retries into one network call', async () => {
    hasActiveSession = true;
    const fetchSpy = vi.spyOn(globalThis, 'fetch');

    const [t1, t2] = await Promise.all([
      authSession.refreshAccessToken(),
      authSession.refreshAccessToken(),
    ]);

    expect(t1).toBe('mock-access-token-1');
    expect(t2).toBe('mock-access-token-1');
    expect(refreshCallCount).toBe(1);

    const refreshCalls = fetchSpy.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.endsWith('/auth/refresh'),
    );
    expect(refreshCalls).toHaveLength(1);
    expect(refreshCalls[0]?.[1]?.credentials).toBe('include');

    // Concurrent 401 retries should trigger only 1 additional refresh
    server.use(
      http.get(`${API_BASE}/collections`, ({ request }) => {
        const auth = request.headers.get('authorization');
        if (auth === 'Bearer mock-access-token-1') {
          return HttpResponse.json(
            { error: { code: 'ACCESS_TOKEN_EXPIRED', message: 'Expired', request_id: 'x' } },
            { status: 401 },
          );
        }
        return HttpResponse.json({
          items: [initialCollection],
          pagination: {
            page: 1,
            page_size: 9,
            total: 1,
            total_pages: 1,
            has_next: false,
            has_prev: false,
          },
        });
      }),
    );

    const [c1, c2] = await Promise.all([
      apiRequest<{ items: Collection[] }>('/collections'),
      apiRequest<{ items: Collection[] }>('/collections'),
    ]);
    expect(c1.items).toHaveLength(1);
    expect(c2.items).toHaveLength(1);
    expect(refreshCallCount).toBe(2);
  });

  it('validates login form, sends credentials include, handles invalid credentials, and logs in', async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    renderApp(['/login']);

    await waitFor(() => {
      expect(screen.getByLabelText(/email/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /^sign in$/i }));
    expect(await screen.findByText(/please enter a valid email address/i)).toBeInTheDocument();

    await user.type(screen.getByLabelText(/email/i), 'ada@example.com');
    await user.type(screen.getByLabelText(/^password$/i), 'wrong-password');
    await user.click(screen.getByRole('button', { name: /^sign in$/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid email or password.');

    await user.clear(screen.getByLabelText(/^password$/i));
    await user.type(screen.getByLabelText(/^password$/i), 'correct-password');
    await user.click(screen.getByRole('button', { name: /^sign in$/i }));

    await waitFor(() => {
      expect(screen.getByText(/welcome back, ada lovelace/i)).toBeInTheDocument();
    });
    expect(await screen.findByText(/no knowledge collections yet/i)).toBeInTheDocument();

    const loginCalls = fetchSpy.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.endsWith('/auth/login'),
    );
    expect(loginCalls.length).toBeGreaterThanOrEqual(1);
    expect(loginCalls[0]?.[1]?.credentials).toBe('include');
  });

  it('validates registration form and navigates to login after creating account', async () => {
    const user = userEvent.setup();
    renderApp(['/register']);

    await waitFor(() => {
      expect(
        screen.getByRole('heading', { name: /create your adigo account/i }),
      ).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText(/full name/i), 'Ada Lovelace');
    await user.type(screen.getByLabelText(/email/i), 'ada@example.com');
    await user.type(screen.getByLabelText(/^password$/i), 'short');
    await user.type(screen.getByLabelText(/confirm password/i), 'mismatch');
    await user.click(screen.getByRole('button', { name: /create account/i }));

    expect(await screen.findByText(/password must be at least 8 characters/i)).toBeInTheDocument();
    expect(screen.getByText(/passwords do not match/i)).toBeInTheDocument();

    await user.clear(screen.getByLabelText(/^password$/i));
    await user.type(screen.getByLabelText(/^password$/i), 'valid-password-123');
    await user.clear(screen.getByLabelText(/confirm password/i));
    await user.type(screen.getByLabelText(/confirm password/i), 'valid-password-123');
    await user.click(screen.getByRole('button', { name: /create account/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /sign in to your account/i })).toBeInTheDocument();
    });
    expect(screen.getByText(/account created successfully/i)).toBeInTheDocument();
  });

  it('supports creating, editing, opening, deleting collections, and logging out', async () => {
    const user = userEvent.setup();
    hasActiveSession = true;
    collectionsStore = [initialCollection];

    renderApp(['/']);

    await waitFor(() => {
      expect(screen.getByText('Transformer Papers')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /new collection/i }));
    await user.type(screen.getByLabelText(/^name$/i), 'RAG Benchmarks');
    await user.type(screen.getByLabelText(/description/i), 'Evaluation datasets');
    await user.click(screen.getByRole('button', { name: /create collection/i }));

    await waitFor(() => {
      expect(screen.getByText('RAG Benchmarks')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /edit rag benchmarks/i }));
    const nameInput = screen.getByLabelText(/^name$/i);
    await user.clear(nameInput);
    await user.type(nameInput, 'RAG Benchmarks v2');
    await user.click(screen.getByRole('button', { name: /save changes/i }));

    await waitFor(() => {
      expect(screen.getByText('RAG Benchmarks v2')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /delete rag benchmarks v2/i }));
    expect(screen.getByRole('dialog')).toHaveTextContent('RAG Benchmarks v2');
    await user.click(screen.getByRole('button', { name: /^delete collection$/i }));

    await waitFor(() => {
      expect(screen.queryByText('RAG Benchmarks v2')).not.toBeInTheDocument();
    });

    await user.click(screen.getByRole('link', { name: /^open$/i }));
    await waitFor(() => {
      expect(screen.getByText(/no documents uploaded yet/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /sign out/i }));
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /sign in to your account/i })).toBeInTheDocument();
    });
    expect(hasActiveSession).toBe(false);
  });

  it('displays API error when collection loading fails and handles degraded health indicator', async () => {
    hasActiveSession = true;
    server.use(
      http.get(`${API_BASE}/collections`, () => {
        return HttpResponse.json(
          {
            error: {
              code: 'INTERNAL_SERVER_ERROR',
              message: 'Database temporarily unreachable.',
              request_id: 'req-err',
            },
          },
          { status: 500 },
        );
      }),
      http.get(`${API_BASE}/health/ready`, () => {
        return HttpResponse.json(
          {
            status: 'degraded',
            services: { mongodb: 'connected', qdrant: 'unavailable', redis: 'connected' },
          },
          { status: 503 },
        );
      }),
    );

    renderApp(['/']);

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('Database temporarily unreachable.');
    });
    await waitFor(() => {
      expect(screen.getByTestId('health-status-badge')).toHaveTextContent(
        'Backend or dependency unavailable',
      );
    });
  });

  it('shows operational health indicator and NotFoundPage for unknown authenticated routes', async () => {
    hasActiveSession = true;
    renderApp(['/non-existent-route']);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /page not found/i })).toBeInTheDocument();
    });
    await waitFor(() => {
      expect(screen.getByTestId('health-status-badge')).toHaveTextContent(
        'All systems operational',
      );
    });
  });
});
