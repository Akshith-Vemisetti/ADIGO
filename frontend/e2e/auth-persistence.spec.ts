import { expect, test } from '@playwright/test';

const API_ORIGIN = 'http://localhost:8000';

test.describe('ADIGO Live Docker Auth Persistence', () => {
  test('register -> login -> dashboard -> multiple reloads keep session -> logout clears cookie', async ({
    page,
    context,
  }) => {
    const uniqueSuffix = `${String(Date.now())}-${Math.random().toString(36).slice(2, 8)}`;
    const email = `e2e_${uniqueSuffix}@example.com`;
    const password = 'e2e-strong-password-123';
    const fullName = 'Playwright E2E User';
    const collectionName = `E2E Corpus ${uniqueSuffix}`;

    const refreshEvents: Array<{ status: number }> = [];
    page.on('response', (response) => {
      if (
        response.url() === `${API_ORIGIN}/api/v1/auth/refresh` &&
        response.request().method() === 'POST'
      ) {
        refreshEvents.push({ status: response.status() });
      }
    });

    // 1. Register
    await page.goto('/register');
    await expect(page.getByRole('heading', { name: /create an account/i })).toBeVisible();

    await page.getByLabel(/full name/i).fill(fullName);
    await page.getByLabel(/email/i).fill(email);
    await page.getByLabel(/^password$/i).fill(password);
    await page.getByLabel(/confirm password/i).fill(password);
    await page.getByRole('button', { name: /create account/i }).click();

    await expect(page.getByRole('heading', { name: /^sign in$/i })).toBeVisible();

    // 2. Login and verify Set-Cookie + browser cookie storage
    const loginResponsePromise = page.waitForResponse(
      (res) => res.url() === `${API_ORIGIN}/api/v1/auth/login` && res.request().method() === 'POST',
    );
    await page.getByLabel(/email/i).fill(email);
    await page.getByLabel(/^password$/i).fill(password);
    await page.getByRole('button', { name: /^sign in$/i }).click();

    const loginResponse = await loginResponsePromise;
    expect(loginResponse.status()).toBe(200);
    const setCookieHeader = await loginResponse.headerValue('set-cookie');
    expect(setCookieHeader).toContain('adigo_refresh_token=');
    expect(setCookieHeader).toContain('HttpOnly');
    expect(setCookieHeader).toContain('SameSite=lax');
    expect(setCookieHeader).toContain('Path=/api/v1/auth');

    await expect(page.getByText(`Welcome back, ${fullName}`)).toBeVisible();
    await expect(page.getByTestId('health-status-badge')).toHaveText(/all systems operational/i);

    const cookiesAfterLogin = await context.cookies(`${API_ORIGIN}/api/v1/auth/refresh`);
    const loginCookie = cookiesAfterLogin.find((c) => c.name === 'adigo_refresh_token');
    expect(loginCookie).toBeDefined();
    expect(loginCookie?.httpOnly).toBe(true);
    expect(loginCookie?.sameSite).toBe('Lax');
    expect(loginCookie?.path).toBe('/api/v1/auth');

    // 3. Create a collection on the dashboard
    await page.getByRole('button', { name: /new collection/i }).click();
    await page.getByLabel(/^name$/i).fill(collectionName);
    await page.getByLabel(/description/i).fill('Persisted across browser reloads');
    await page.getByRole('button', { name: /^create collection$/i }).click();
    await expect(page.getByRole('heading', { name: collectionName })).toBeVisible();

    // 4. Reload #1: verify single refresh call (200) and session + collections preserved
    refreshEvents.length = 0;
    await page.reload({ waitUntil: 'networkidle' });

    await expect(page.getByText(`Welcome back, ${fullName}`)).toBeVisible();
    await expect(page.getByRole('heading', { name: collectionName })).toBeVisible();
    expect(refreshEvents).toEqual([{ status: 200 }]);

    const cookiesAfterReload1 = await context.cookies(`${API_ORIGIN}/api/v1/auth/refresh`);
    const reload1Cookie = cookiesAfterReload1.find((c) => c.name === 'adigo_refresh_token');
    expect(reload1Cookie).toBeDefined();
    expect(reload1Cookie?.value).not.toBe(loginCookie?.value);

    // 5. Reload #2: verify single refresh call (200) again and collection still visible
    refreshEvents.length = 0;
    await page.reload({ waitUntil: 'networkidle' });

    await expect(page.getByText(`Welcome back, ${fullName}`)).toBeVisible();
    await expect(page.getByRole('heading', { name: collectionName })).toBeVisible();
    expect(refreshEvents).toEqual([{ status: 200 }]);

    // Clean up test collection
    await page.getByRole('button', { name: `Delete ${collectionName}` }).click();
    await page.getByRole('button', { name: /^delete collection$/i }).click();
    await expect(page.getByRole('heading', { name: collectionName })).not.toBeVisible();

    // 6. Logout clears cookie and prevents session restoration on reload
    await page.getByRole('button', { name: 'Account menu' }).click();
    await page.getByRole('button', { name: /sign out/i }).click();
    await expect(page.getByRole('heading', { name: /^sign in$/i })).toBeVisible();

    const cookiesAfterLogout = await context.cookies(`${API_ORIGIN}/api/v1/auth/refresh`);
    expect(cookiesAfterLogout.find((c) => c.name === 'adigo_refresh_token')).toBeUndefined();

    await page.goto('/');
    await expect(page.getByRole('heading', { name: /^sign in$/i })).toBeVisible();
  });
});
