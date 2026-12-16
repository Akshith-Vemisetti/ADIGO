import { expect, test } from '@playwright/test';

const API_ORIGIN = 'http://localhost:8000';
const QDRANT_ORIGIN = 'http://localhost:6333';

test.describe('ADIGO Live Docker Document Upload & Ingestion', () => {
  test('uploads document, processes via ARQ + FastEmbed, indexes in Qdrant, reprocesses, and deletes cleanly', async ({
    page,
  }) => {
    test.setTimeout(180_000);
    const suffix = `${String(Date.now())}-${Math.random().toString(36).slice(2, 7)}`;
    const email = `ingest_${suffix}@example.com`;
    const password = 'ingest-strong-password-123';
    const fullName = 'Ingestion E2E User';
    const collectionName = `Ingestion Corpus ${suffix}`;
    const filename = `adigo-guide-${suffix}.md`;

    // 1. Register & Login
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

    // 2. Create & open collection
    await page.getByRole('button', { name: /new collection/i }).click();
    await page.getByLabel(/^name$/i).fill(collectionName);
    await page.getByRole('button', { name: /^create collection$/i }).click();
    await expect(
      page.getByRole('main').getByRole('heading', { name: collectionName, exact: true }),
    ).toBeVisible();

    await page
      .getByRole('link', { name: `Open ${collectionName}` })
      .click();
    await expect(
      page.getByRole('main').getByRole('heading', { name: collectionName, exact: true }),
    ).toBeVisible();

    // 3. Upload a valid Markdown file and an invalid .exe file in one mixed batch
    const uploadResponsePromise = page.waitForResponse(
      (res) =>
        res.url().includes('/documents') &&
        res.request().method() === 'POST' &&
        res.status() === 202,
    );

    const fileInput = page.getByTestId('document-file-input');
    await fileInput.setInputFiles([
      {
        name: filename,
        mimeType: 'text/markdown',
        buffer: Buffer.from(
          `# ADIGO Ingestion Architecture (${suffix})\n\n` +
            'ADIGO uses local FastEmbed BAAI/bge-small-en-v1.5 dense embeddings (384 dimensions) ' +
            'paired with Qdrant/bm25 sparse vectors and IDF scaling inside Qdrant.\n\n' +
            '## Asynchronous Processing\n\n' +
            'Redis and ARQ coordinate non-blocking background ingestion jobs with retries and safe status tracking.\n',
        ),
      },
      {
        name: 'blocked.exe',
        mimeType: 'application/octet-stream',
        buffer: Buffer.from('MZ\x90\x00'),
      },
    ]);

    const uploadRes = await uploadResponsePromise;
    const uploadPayload = (await uploadRes.json()) as {
      accepted: Array<{ id: string }>;
      rejected: Array<{ code: string }>;
    };
    expect(uploadPayload.accepted).toHaveLength(1);
    expect(uploadPayload.rejected).toHaveLength(1);
    expect(uploadPayload.rejected[0]?.code).toBe('UNSUPPORTED_FILE_TYPE');
    const docId = uploadPayload.accepted[0].id;

    // 4. Wait for live status polling to reach Completed (first run may download FastEmbed ONNX model)
    const row = page.getByTestId(`document-row-${docId}`);
    await expect(row).toBeVisible();
    await expect(row).toContainText('Completed', { timeout: 120_000 });
    await expect(row).toContainText(/\d+ chunk/);

    // 5. Verify Qdrant actually holds indexed vectors for this document_id
    const qdrantScrollRes = await page.request.post(
      `${QDRANT_ORIGIN}/collections/adigo_chunks/points/scroll`,
      {
        data: {
          filter: {
            must: [{ key: 'document_id', match: { value: docId } }],
          },
          limit: 10,
          with_payload: true,
        },
      },
    );
    expect(qdrantScrollRes.status()).toBe(200);
    const qdrantScrollJson = (await qdrantScrollRes.json()) as {
      result: { points: Array<{ payload: Record<string, unknown> }> };
    };
    expect(qdrantScrollJson.result.points.length).toBeGreaterThanOrEqual(1);
    expect(qdrantScrollJson.result.points[0]?.payload.source_name).toBe(filename);

    // 6. Trigger Reprocess and verify it returns to Completed
    const reprocessPromise = page.waitForResponse(
      (res) => res.url().includes('/reprocess') && res.request().method() === 'POST',
    );
    await page.getByRole('button', { name: `Reprocess ${filename}` }).click();
    const reprocessRes = await reprocessPromise;
    expect([200, 202]).toContain(reprocessRes.status());
    await expect(row)
      .not.toContainText('Completed', { timeout: 10_000 })
      .catch(() => undefined);
    await expect(row).toContainText('Completed', { timeout: 60_000 });

    // 7. Delete document and verify Qdrant points are cleaned up
    const deletePromise = page.waitForResponse(
      (res) => res.url().includes(`/documents/${docId}`) && res.request().method() === 'DELETE',
    );
    await page.getByRole('button', { name: `Delete ${filename}` }).click();
    await page.getByRole('button', { name: /^delete document$/i }).click();
    expect((await deletePromise).status()).toBe(204);
    await expect(row).not.toBeVisible();

    const qdrantAfterDelete = await page.request.post(
      `${QDRANT_ORIGIN}/collections/adigo_chunks/points/scroll`,
      {
        data: {
          filter: {
            must: [{ key: 'document_id', match: { value: docId } }],
          },
          limit: 10,
        },
      },
    );
    const afterDeleteJson = (await qdrantAfterDelete.json()) as {
      result: { points: Array<unknown> };
    };
    expect(afterDeleteJson.result.points).toHaveLength(0);

    // 8. Clean up test collection
    await page.getByRole('button', { name: /^delete$/i }).click();
    await page.getByRole('button', { name: /^delete collection$/i }).click();
    await expect(page).toHaveURL(`${API_ORIGIN.replace('8000', '5173')}/`);
  });
});
