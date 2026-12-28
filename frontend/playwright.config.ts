import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { defineConfig, devices, webkit } from '@playwright/test'

// E2E runs against the production build served under the GitHub Pages subpath, so
// base-path bugs show up locally. PORT lets parallel agents avoid collisions.
const PORT = Number(process.env.E2E_PORT ?? 4173)
const BASE = '/vision-playground/'
const OUT = PORT === 4173 ? 'dist' : `dist-e2e-${PORT}`

// On hosts without WebKit's system codecs, scripts/setup-webkit-libs.sh stages them in
// .tools/webkit-libs and WebKit is started through scripts/webkit-run.sh. On a host with
// `playwright install-deps` done (e.g. CI) the folder is absent and the default is used.
const webkitLibs = resolve(import.meta.dirname, '../.tools/webkit-libs')
const webkitLaunch = existsSync(webkitLibs)
  ? {
      executablePath: resolve(import.meta.dirname, '../scripts/webkit-run.sh'),
      env: { ...process.env, ORIMIRU_WEBKIT_LIBS: webkitLibs, ORIMIRU_WEBKIT_DIR: dirname(webkit.executablePath()) } as Record<string, string>,
    }
  : {}

export default defineConfig({
  testDir: './e2e',
  outputDir: PORT === 4173 ? 'test-results' : `test-results-${PORT}`,
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: [['list']],
  timeout: 30_000,
  use: {
    baseURL: `http://127.0.0.1:${PORT}${BASE}`,
    trace: 'retain-on-failure',
    locale: 'ja-JP',
  },
  webServer: {
    command: `ORIMIRU_BASE=${BASE} ORIMIRU_OUT_DIR=${OUT} npx vite build && node ../scripts/serve-pages.mjs ${OUT} ${PORT} ${BASE}`,
    url: `http://127.0.0.1:${PORT}${BASE}`,
    reuseExistingServer: false,
    timeout: 120_000,
  },
  projects: [
    { name: 'desktop-chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } } },
    { name: 'mobile-chromium', use: { ...devices['Pixel 7'], viewport: { width: 390, height: 844 } } },
    { name: 'mobile-webkit', use: { ...devices['iPhone 14'], viewport: { width: 390, height: 844 }, launchOptions: webkitLaunch } },
    { name: 'desktop-webkit', use: { ...devices['Desktop Safari'], viewport: { width: 1440, height: 900 }, launchOptions: webkitLaunch } },
  ],
})
