import { expect, test } from '@playwright/test';

const API_ORIGIN = 'http://localhost:8000';
const IS_LIVE_LLM = process.env.RUN_LIVE_LLM_TESTS === 'true';

test.describe('ADIGO Phase 6 Adaptive Retrieval & Grounded RAG Chat E2E', () => {
  test('full flow: multi-doc ingest -> factual + follow-up + comparative chat (Groq -> Gemini) -> citations -> reload -> delete -> logout', async ({
    page,
  }) => {
    test.setTimeout(180_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    const suffix = `${String(Date.now())}-${Math.random().toString(36).slice(2, 7)}`;
    const email = `chat_e2e_${suffix}@example.com`;
    const password = 'chat-strong-password-123';
    const fullName = 'Chat E2E Researcher';
    const collectionName = `RAG Corpus ${suffix}`;
    const filename1 = `architecture-${suffix}.md`;
    const filename2 = `worker-notes-${suffix}.txt`;

    // 1. Register & login
    const pageErrors: string[] = [];
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    const consoleErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error' && !msg.text().includes('401 (Unauthorized)')) {
        consoleErrors.push(msg.text());
      }
    });

    await page.goto('/register');
    await page.getByLabel(/full name/i).fill(fullName);
    await page.getByLabel(/email/i).fill(email);
    await page.getByLabel(/^password$/i).fill(password);
    await page.getByLabel(/confirm password/i).fill(password);
    await page.getByRole('button', { name: /create account/i }).click();

    await expect(page.getByRole('heading', { name: /^sign in$/i })).toBeVisible();
    await page.getByLabel(/email/i).fill(email);
    await page.getByLabel(/^password$/i).fill(password);
    await page.getByRole('button', { name: /^sign in$/i }).click();
    await expect(page.getByText(`Welcome back, ${fullName}`)).toBeVisible();
    await expect(
      page.getByRole('main').getByRole('heading', { name: 'Recent collections', exact: true }),
    ).toBeVisible();
    await expect(
      page.getByRole('main').getByRole('heading', { name: 'Recent conversations' }),
    ).toBeVisible();

    // 2. Create collection & upload two complementary documents (Markdown + TXT)
    await page.getByRole('button', { name: /new collection/i }).click();
    await page.getByLabel(/^name$/i).fill(collectionName);
    await page.getByRole('button', { name: /^create collection$/i }).click();
    await page.getByRole('link', { name: `Open ${collectionName}` }).click();

    const uploadPromise = page.waitForResponse(
      (res) => res.url().includes('/documents') && res.request().method() === 'POST',
    );
    await page.getByTestId('document-file-input').setInputFiles([
      {
        name: filename1,
        mimeType: 'text/markdown',
        buffer: Buffer.from(
          `# ADIGO Grounded Retrieval (${suffix})\n\n` +
            'ADIGO uses BAAI/bge-small-en-v1.5 dense vectors stored in Qdrant with 384 dimensions.\n\n' +
            '## Hybrid Fusion & Reranking\n\n' +
            'Reciprocal Rank Fusion combines dense vectors and Qdrant/bm25 lexical search before local Xenova MiniLM reranking.\n',
        ),
      },
      {
        name: filename2,
        mimeType: 'text/plain',
        buffer: Buffer.from(
          `ADIGO Worker & Storage Notes (${suffix})\n\n` +
            'MongoDB stores users, collections, conversations, and citation metadata.\n' +
            'ARQ background workers process uploaded documents via Redis queues.\n',
        ),
      },
    ]);
    const uploadRes = await uploadPromise;
    expect(uploadRes.status()).toBe(202);
    const accepted = ((await uploadRes.json()) as { accepted: Array<{ id: string }> }).accepted;
    const docId1 = accepted[0].id;
    const docId2 = accepted[1].id;

    await expect(page.getByTestId(`document-row-${docId1}`)).toContainText('Completed', {
      timeout: 120_000,
    });
    await expect(page.getByTestId(`document-row-${docId2}`)).toContainText('Completed', {
      timeout: 120_000,
    });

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

        const qLower = body.content.toLowerCase();
        const isComparative = qLower.includes('compare') || qLower.includes('mongodb');
        const isFollowup = qLower.includes('what reranker') || qLower.includes('it use');
        const provider = isComparative ? 'gemini' : 'groq';
        const model = isComparative ? 'gemini-3.5-flash-lite' : 'openai/gpt-oss-120b';

        let answer = 'ADIGO indexes 384-dimensional BGE dense vectors in Qdrant [1].';
        let citations: Array<Record<string, unknown>> = [
          {
            citation_id: 1,
            document_id: docId1,
            document_name: filename1,
            chunk_id: `chunk-${docId1}-0`,
            page_number: null,
            section: `ADIGO Grounded Retrieval (${suffix})`,
            excerpt:
              'ADIGO uses BAAI/bge-small-en-v1.5 dense vectors stored in Qdrant with 384 dimensions.',
            file_type: 'md',
            source_deleted: false,
          },
        ];

        if (isFollowup) {
          answer = 'After RRF fusion, it uses the local Xenova MiniLM cross-encoder reranker [1].';
          citations = [
            {
              citation_id: 1,
              document_id: docId1,
              document_name: filename1,
              chunk_id: `chunk-${docId1}-1`,
              page_number: null,
              section: 'Hybrid Fusion & Reranking',
              excerpt:
                'Reciprocal Rank Fusion combines dense vectors and Qdrant/bm25 lexical search before local Xenova MiniLM reranking.',
              file_type: 'md',
              source_deleted: false,
            },
          ];
        } else if (isComparative) {
          answer =
            'Qdrant holds dense and BM25 vectors [1], while MongoDB stores conversations and citations [2].';
          citations = [
            {
              citation_id: 1,
              document_id: docId1,
              document_name: filename1,
              chunk_id: `chunk-${docId1}-1`,
              page_number: null,
              section: 'Hybrid Fusion & Reranking',
              excerpt:
                'Reciprocal Rank Fusion combines dense vectors and Qdrant/bm25 lexical search before local Xenova MiniLM reranking.',
              file_type: 'md',
              source_deleted: false,
            },
            {
              citation_id: 2,
              document_id: docId2,
              document_name: filename2,
              chunk_id: `chunk-${docId2}-0`,
              page_number: null,
              section: null,
              excerpt: 'MongoDB stores users, collections, conversations, and citation metadata.',
              file_type: 'txt',
              source_deleted: false,
            },
          ];
        }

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
            citations,
            token_usage: { input_tokens: 40, output_tokens: 15, total_tokens: 55 },
            latency_ms: 150,
            error_code: null,
            created_at: new Date().toISOString(),
            completed_at: new Date().toISOString(),
          },
        );

        const stageFrames = [
          `event: status\ndata: ${JSON.stringify({ stage: 'understanding_question' })}\n\n`,
          ...(isFollowup
            ? [`event: status\ndata: ${JSON.stringify({ stage: 'rewriting_query' })}\n\n`]
            : []),
          `event: status\ndata: ${JSON.stringify({ stage: 'searching_documents' })}\n\n`,
          `event: status\ndata: ${JSON.stringify({ stage: 'fusing_results' })}\n\n`,
          `event: status\ndata: ${JSON.stringify({ stage: 'diversifying_results' })}\n\n`,
          `event: status\ndata: ${JSON.stringify({ stage: 'generating_answer', provider, model })}\n\n`,
        ].join('');

        const sseBody =
          stageFrames +
          `event: token\ndata: ${JSON.stringify({ content: answer })}\n\n` +
          `event: citations\ndata: ${JSON.stringify({ citations })}\n\n` +
          `event: done\ndata: ${JSON.stringify({
            message_id: `a-${String(mockedMessages.length)}`,
            user_message_id: `u-${String(mockedMessages.length - 1)}`,
            content: answer,
            provider,
            model,
            citations,
            token_usage: { input_tokens: 40, output_tokens: 15, total_tokens: 55 },
            latency_ms: 150,
            insufficient_evidence: false,
            degraded: false,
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

    // 3. Open the collection's Conversations tab -> create conversation -> confirm Groq default
    await page
      .getByRole('navigation', { name: 'Collection tabs' })
      .getByRole('link', { name: 'Conversations' })
      .click();
    await page.getByRole('button', { name: 'New chat' }).click();
    const breadcrumb = page.getByRole('navigation', { name: 'Breadcrumb' });
    await expect(breadcrumb.getByRole('link', { name: 'Collections' })).toBeVisible();
    await expect(breadcrumb.getByRole('link', { name: collectionName })).toBeVisible();
    await expect(page.getByRole('heading', { level: 1, name: 'New Chat' })).toBeVisible();
    const modelSelect = page.getByTestId('model-selector');
    await expect(modelSelect).toHaveValue('groq:openai/gpt-oss-120b');

    // 4. Ask first grounded question with Groq
    await page.getByTestId('chat-question-input').fill('What embedding dimensions does ADIGO use?');
    await page.getByTestId('send-question-button').click();
    await expect(page.getByText(/384/i).first()).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('streaming-assistant-bubble')).not.toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByRole('heading', { level: 1 })).not.toHaveText(collectionName);

    // Open citation badge [1]
    await page.getByTestId('citation-badge-1').first().click();
    await expect(page.getByTestId('citation-source-panel')).toBeVisible();
    await expect(page.getByTestId('citation-source-panel')).toContainText(filename1);
    await expect(page.getByTestId('citation-section-badge')).toBeVisible();
    await page.getByRole('button', { name: /close citation panel/i }).click();
    await expect(page.getByTestId('citation-source-panel')).not.toBeVisible();

    const toolbarBounds = await page.getByTestId('chat-settings').boundingBox();
    const transcriptBounds = await page.getByTestId('chat-transcript').boundingBox();
    expect(toolbarBounds).not.toBeNull();
    expect(transcriptBounds).not.toBeNull();
    const toolbarHeight = Math.round(toolbarBounds?.height ?? 0);
    const transcriptHeight = Math.round(transcriptBounds?.height ?? 0);
    console.log(
      `[chat layout 1440x900, citation closed] toolbar=${String(toolbarHeight)}px transcript=${String(transcriptHeight)}px`,
    );
    expect(toolbarHeight).toBeLessThan(80);
    expect(transcriptHeight).toBeGreaterThan(467);
    await page.screenshot({ path: test.info().outputPath('chat-desktop-light.png') });

    await page.setViewportSize({ width: 1366, height: 768 });
    const shortTranscriptBounds = await page.getByTestId('chat-transcript').boundingBox();
    const shortComposerBounds = await page.locator('form').boundingBox();
    const shortTranscriptHeight = Math.round(shortTranscriptBounds?.height ?? 0);
    const shortComposerBottom = (shortComposerBounds?.y ?? 0) + (shortComposerBounds?.height ?? 0);
    const shortPageWidth = await page
      .locator('html')
      .evaluate((root: { scrollWidth: number }) => root.scrollWidth);
    const shortViewportWidth = page.viewportSize()?.width ?? 0;
    console.log(
      `[chat layout 1366x768] transcript=${String(shortTranscriptHeight)}px composerBottom=${String(shortComposerBottom)}px pageWidth=${String(shortPageWidth)}px`,
    );
    expect(shortTranscriptHeight).toBeGreaterThan(300);
    expect(shortComposerBottom).toBeLessThanOrEqual(768);
    expect(shortPageWidth).toBeLessThanOrEqual(shortViewportWidth);
    await page.setViewportSize({ width: 1440, height: 900 });

    // 4b. Follow-up question with Groq preserving original wording
    await page.getByTestId('chat-question-input').fill('What reranker does it use after fusion?');
    await page.getByTestId('send-question-button').click();
    await expect(page.getByText(/Xenova MiniLM/i).first()).toBeVisible({ timeout: 30_000 });

    // 5. Switch conversation model to Gemini and ask comparative multi-doc question
    await modelSelect.selectOption('gemini:gemini-3.5-flash-lite');
    await expect(modelSelect).toHaveValue('gemini:gemini-3.5-flash-lite');

    await page
      .getByTestId('chat-question-input')
      .fill('Compare how Qdrant and MongoDB roles differ across these notes.');
    await page.getByTestId('send-question-button').click();
    // Confirm both Groq and Gemini metadata badges appear on their respective assistant messages
    await expect(
      page.getByTestId('assistant-model-badge').filter({ hasText: 'GPT-OSS 120B' }),
    ).toHaveCount(2, { timeout: 30_000 });
    await expect(
      page.getByTestId('assistant-model-badge').filter({ hasText: 'Gemini 3.5 Flash-Lite' }),
    ).toHaveCount(1, { timeout: 30_000 });
    await expect(
      page.locator('[data-testid^="source-chip-"]').filter({ hasText: filename2 }).first(),
    ).toBeVisible({ timeout: 30_000 });

    // Mocked provider-error check during post-revision verification (zero live Groq calls).
    await page.route('**/api/v1/conversations/*/messages/stream', async (route) => {
      const sse = [
        'event: stage\ndata: ' + JSON.stringify({ stage: 'verifying_answer' }) + '\n\n',
        'event: error\ndata: ' +
          JSON.stringify({
            code: 'PROVIDER_RATE_LIMITED',
            message: "Groq's rate limit interrupted answer verification. Please try again later.",
            retry_after_seconds: 30,
          }) +
          '\n\n',
      ].join('');
      await route.fulfill({ status: 200, contentType: 'text/event-stream', body: sse });
    });
    const chatInput = page.getByTestId('chat-question-input');
    await chatInput.fill('mocked rate limit during verification');
    await page.getByTestId('send-question-button').click();
    await expect(page.getByTestId('chat-error-banner')).toBeVisible();
    await expect(page.getByTestId('chat-error-banner')).toContainText('PROVIDER_RATE_LIMITED');
    await expect(page.getByTestId('chat-error-banner')).toContainText(
      'Provider temporarily rate-limited',
    );
    await expect(chatInput).toBeEnabled();
    await expect(page.getByRole('button', { name: /stop/i })).toHaveCount(0);
    await expect(page.getByText('Development expands')).toHaveCount(0);
    await chatInput.fill('fresh draft after error');
    await expect(page.getByTestId('send-question-button')).toBeEnabled();
    await page.unroute('**/api/v1/conversations/*/messages/stream');
    await page
      .locator('[data-testid^="source-chip-"]')
      .filter({ hasText: filename2 })
      .first()
      .click();
    await expect(page.getByTestId('citation-source-panel')).toContainText(filename2);
    await page.screenshot({ path: test.info().outputPath('chat-desktop-light-citation.png') });

    await page.setViewportSize({ width: 390, height: 844 });
    const mobileTranscriptBounds = await page.getByTestId('chat-transcript').boundingBox();
    const mobileComposerBounds = await page.locator('form').boundingBox();
    const mobilePageWidth = await page
      .locator('html')
      .evaluate((root: { scrollWidth: number }) => root.scrollWidth);
    const mobileViewportWidth = page.viewportSize()?.width ?? 0;
    const mobileTranscriptHeight = Math.round(mobileTranscriptBounds?.height ?? 0);
    const mobileComposerBottom =
      (mobileComposerBounds?.y ?? 0) + (mobileComposerBounds?.height ?? 0);
    console.log(
      `[chat layout 390x844] transcript=${String(mobileTranscriptHeight)}px composerBottom=${String(mobileComposerBottom)}px pageWidth=${String(mobilePageWidth)}px`,
    );
    expect(mobilePageWidth).toBeLessThanOrEqual(mobileViewportWidth);
    expect(mobileTranscriptHeight).toBeGreaterThan(100);
    expect(mobileComposerBottom).toBeLessThanOrEqual(844);
    await page.screenshot({ path: test.info().outputPath('chat-mobile-light-citation.png') });

    await page.getByRole('button', { name: /close citation panel/i }).click();
    await page.screenshot({ path: test.info().outputPath('chat-mobile-light.png') });
    await page.getByRole('button', { name: 'Account menu' }).click();
    await page.getByRole('button', { name: 'Switch to dark theme' }).click();
    await expect(page.getByRole('button', { name: 'Switch to light theme' })).toBeVisible();
    await page.getByRole('button', { name: 'Account menu' }).click();
    await page
      .locator('[data-testid^="source-chip-"]')
      .filter({ hasText: filename2 })
      .first()
      .click();
    await expect(page.getByTestId('citation-source-panel')).toContainText(filename2);
    await page.screenshot({ path: test.info().outputPath('chat-mobile-dark-citation.png') });
    await page.setViewportSize({ width: 1440, height: 900 });

    // 6. Reload browser -> confirm session & persisted messages remain
    await page.reload();
    await expect(page.getByText(/MongoDB/i).first()).toBeVisible({ timeout: 20_000 });

    // 7. Delete the conversation from its collection list
    await page
      .getByRole('navigation', { name: 'Collection tabs' })
      .getByRole('link', { name: 'Conversations' })
      .click();
    await page
      .getByLabel(/^Actions for /)
      .first()
      .click();
    await page
      .getByRole('button', { name: /^Delete /i })
      .first()
      .click();
    await page.getByTestId('confirm-delete-conversation-button').click();
    await page.getByRole('main').getByRole('link', { name: 'Documents', exact: true }).click();
    await expect(
      page.getByRole('main').getByRole('heading', { name: collectionName }),
    ).toBeVisible();

    await page
      .getByRole('button', { name: /^Delete$/i })
      .first()
      .click();
    await page.getByRole('button', { name: /^Delete collection$/i }).click();
    await expect(page).toHaveURL('/');
    await expect(page.getByText(collectionName)).toHaveCount(0);

    await page.getByRole('button', { name: 'Account menu' }).click();
    await page.getByRole('button', { name: /sign out/i }).click();
    await expect(page).toHaveURL('/login');
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });
});
