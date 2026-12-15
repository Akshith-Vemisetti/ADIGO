import { expect, test } from '@playwright/test';

const API_ORIGIN = 'http://localhost:8000';
const IS_LIVE_LLM = process.env.RUN_LIVE_LLM_TESTS === 'true';

test.describe('ADIGO Phase 4 Grounded RAG Chat E2E', () => {
  test('full flow: ingest doc -> chat (Groq default -> Gemini switch) -> citations -> reload -> stop -> delete -> logout', async ({
    page,
  }) => {
    test.setTimeout(180_000);
    const suffix = `${String(Date.now())}-${Math.random().toString(36).slice(2, 7)}`;
    const email = `chat_e2e_${suffix}@example.com`;
    const password = 'chat-strong-password-123';
    const fullName = 'Chat E2E Researcher';
    const collectionName = `RAG Corpus ${suffix}`;
    const filename = `architecture-${suffix}.md`;

    // 1. Register & login
    await page.goto('/register');
    await page.getByLabel(/full name/i).fill(fullName);
    await page.getByLabel(/email/i).fill(email);
    await page.getByLabel(/^password$/i).fill(password);
    await page.getByLabel(/confirm password/i).fill(password);
    await page.getByRole('button', { name: /create account/i }).click();

    await expect(page.getByRole('heading', { name: /sign in to your account/i })).toBeVisible();
    await page.getByLabel(/email/i).fill(email);
    await page.getByLabel(/^password$/i).fill(password);
    await page.getByRole('button', { name: /^sign in$/i }).click();
    await expect(page.getByText(`Welcome back, ${fullName}`)).toBeVisible();

    // 2. Create collection & upload a Markdown document
    await page.getByRole('button', { name: /new collection/i }).click();
    await page.getByLabel(/^name$/i).fill(collectionName);
    await page.getByRole('button', { name: /^create collection$/i }).click();
    await page
      .getByRole('link', { name: /^open$/i })
      .first()
      .click();

    const uploadPromise = page.waitForResponse(
      (res) => res.url().includes('/documents') && res.request().method() === 'POST',
    );
    await page.getByTestId('document-file-input').setInputFiles([
      {
        name: filename,
        mimeType: 'text/markdown',
        buffer: Buffer.from(
          `# ADIGO Grounded Retrieval (${suffix})\n\n` +
            'ADIGO uses BAAI/bge-small-en-v1.5 dense vectors stored in Qdrant with 384 dimensions.\n\n' +
            '## Database Layer\n\n' +
            'ADIGO stores users, collections, conversations, and citations in MongoDB.\n',
        ),
      },
    ]);
    const uploadRes = await uploadPromise;
    expect(uploadRes.status()).toBe(202);
    const docId = ((await uploadRes.json()) as { accepted: Array<{ id: string }> }).accepted[0].id;

    const row = page.getByTestId(`document-row-${docId}`);
    await expect(row).toContainText('Completed', { timeout: 120_000 });

    // For routine E2E runs without consuming free-tier API quota, mock only /messages/stream & /messages replay
    const mockedMessages: Array<Record<string, unknown>> = [];
    let activeMockConvId = '';
    if (!IS_LIVE_LLM) {
      await page.route(`${API_ORIGIN}/api/v1/conversations/*/messages/stream`, async (route) => {
        const url = route.request().url();
        const convMatch = url.match(/\/conversations\/([^/]+)\/messages\/stream/);
        activeMockConvId = convMatch?.[1] ?? '';
        const body = route.request().postDataJSON() as {
          content: string;
          client_message_id: string;
        };

        const isSecond = body.content.toLowerCase().includes('mongodb');
        const provider = isSecond ? 'gemini' : 'groq';
        const model = isSecond ? 'gemini-3.5-flash-lite' : 'openai/gpt-oss-120b';
        const answer = isSecond
          ? 'Conversations and citations are stored in MongoDB [1].'
          : 'ADIGO indexes 384-dimensional BGE dense vectors in Qdrant [1].';
        const citation = {
          citation_id: 1,
          document_id: docId,
          document_name: filename,
          chunk_id: `chunk-${docId}-0`,
          page_number: null,
          section: isSecond ? 'Database Layer' : `ADIGO Grounded Retrieval (${suffix})`,
          excerpt: isSecond
            ? 'ADIGO stores users, collections, conversations, and citations in MongoDB.'
            : 'ADIGO uses BAAI/bge-small-en-v1.5 dense vectors stored in Qdrant with 384 dimensions.',
          file_type: 'md',
          source_deleted: false,
        };

        mockedMessages.push(
          {
            id: `u-${String(mockedMessages.length + 1)}`,
            conversation_id: activeMockConvId,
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
            created_at: new Date().toISOString(),
            completed_at: new Date().toISOString(),
          },
          {
            id: `a-${String(mockedMessages.length + 2)}`,
            conversation_id: activeMockConvId,
            role: 'assistant',
            content: answer,
            status: 'completed',
            provider,
            model,
            client_message_id: null,
            citations: [citation],
            token_usage: { input_tokens: 40, output_tokens: 15, total_tokens: 55 },
            latency_ms: 150,
            error_code: null,
            created_at: new Date().toISOString(),
            completed_at: new Date().toISOString(),
          },
        );

        const sseBody =
          `event: status\ndata: ${JSON.stringify({ stage: 'retrieving' })}\n\n` +
          `event: status\ndata: ${JSON.stringify({ stage: 'generating', provider, model })}\n\n` +
          `event: token\ndata: ${JSON.stringify({ content: answer })}\n\n` +
          `event: citations\ndata: ${JSON.stringify({ citations: [citation] })}\n\n` +
          `event: done\ndata: ${JSON.stringify({
            message_id: `a-${String(mockedMessages.length)}`,
            user_message_id: `u-${String(mockedMessages.length - 1)}`,
            content: answer,
            provider,
            model,
            citations: [citation],
            token_usage: { input_tokens: 40, output_tokens: 15, total_tokens: 55 },
            latency_ms: 150,
            insufficient_evidence: false,
          })}\n\n`;

        await route.fulfill({
          status: 200,
          contentType: 'text/event-stream',
          body: sseBody,
        });
      });

      await page.route(`${API_ORIGIN}/api/v1/conversations/*/messages?*`, async (route) => {
        if (activeMockConvId && route.request().url().includes(activeMockConvId)) {
          await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
              items: mockedMessages,
              pagination: {
                page: 1,
                page_size: 100,
                total: mockedMessages.length,
                total_pages: 1,
                has_next: false,
                has_prev: false,
              },
            }),
          });
          return;
        }
        await route.continue();
      });
    }

    // 3. Open Chat -> create conversation -> confirm Groq default
    await page.getByTestId('open-research-chat-button').click();
    await page.getByTestId('new-conversation-button').click();
    const modelSelect = page.getByTestId('model-selector');
    await expect(modelSelect).toHaveValue('groq:openai/gpt-oss-120b');

    // 4. Ask first grounded question with Groq
    await page.getByTestId('chat-question-input').fill('What embedding dimensions does ADIGO use?');
    await page.getByTestId('send-question-button').click();
    await expect(page.getByText(/384/i)).toBeVisible({ timeout: 30_000 });

    // Open citation badge [1]
    await page.getByTestId('citation-badge-1').first().click();
    await expect(page.getByTestId('citation-source-panel')).toBeVisible();
    await expect(page.getByTestId('citation-source-panel')).toContainText(filename);
    await expect(page.getByTestId('citation-section-badge')).toBeVisible();

    // 5. Switch conversation model to Gemini and ask follow-up question
    await modelSelect.selectOption('gemini:gemini-3.5-flash-lite');
    await expect(modelSelect).toHaveValue('gemini:gemini-3.5-flash-lite');

    await page
      .getByTestId('chat-question-input')
      .fill('Where does ADIGO store conversations and MongoDB metadata?');
    await page.getByTestId('send-question-button').click();
    await expect(page.getByText(/MongoDB/i).first()).toBeVisible({ timeout: 30_000 });

    // Confirm both Groq and Gemini metadata badges appear on their respective assistant messages
    await expect(
      page.getByTestId('assistant-model-badge').filter({ hasText: 'GPT-OSS 120B' }),
    ).toBeVisible();
    await expect(
      page.getByTestId('assistant-model-badge').filter({ hasText: 'Gemini 3.5 Flash-Lite' }),
    ).toBeVisible();

    // 6. Reload browser -> confirm session & persisted messages remain
    await page.reload();
    await expect(page.getByText(/MongoDB/i).first()).toBeVisible({ timeout: 20_000 });

    // 7. Delete conversation -> navigate back to collection -> delete collection -> logout
    await page
      .getByRole('button', { name: /^Delete /i })
      .first()
      .click();
    await page.getByTestId('confirm-delete-conversation-button').click();
    await page.getByRole('link', { name: /documents/i }).click();
    await expect(page.getByRole('heading', { name: collectionName })).toBeVisible();

    await page
      .getByRole('button', { name: /^Delete$/i })
      .first()
      .click();
    await page.getByRole('button', { name: /^Delete collection$/i }).click();
    await expect(page).toHaveURL('/');

    await page.getByRole('button', { name: /sign out|logout/i }).click();
    await expect(page).toHaveURL('/login');
  });
});
