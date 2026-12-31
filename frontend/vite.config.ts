/// <reference types="vitest/config" />
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { resolve } from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

// Static hosting for a single-page app. GitHub Pages serves `about.html` for `/about`, so a
// copy of index.html per route makes deep links answer 200 (link previews and crawlers
// treat a 404 as a dead page even when the app renders). 404.html stays as the fallback for
// anything else, where the router shows the not-found page.
const STATIC_ROUTES = ['playground', 'projects', 'about', 'contact']

function spaFallback(): Plugin {
  return {
    name: 'orimiru-spa-fallback',
    apply: 'build',
    closeBundle() {
      const dist = resolve(import.meta.dirname, outDir)
      const index = resolve(dist, 'index.html')
      copyFileSync(index, resolve(dist, '404.html'))
      const demoIds = readdirSync(resolve(import.meta.dirname, 'src/demos'), { withFileTypes: true })
        .filter((d) => d.isDirectory() && existsSync(resolve(import.meta.dirname, 'src/demos', d.name, 'metadata.ts')))
        .map((d) => d.name)
      // A demo marked `unlisted: true` is not published: no page, and its files are removed.
      const unlisted = demoIds.filter((id) => /^\s*unlisted:\s*true\b/m.test(readFileSync(resolve(import.meta.dirname, 'src/demos', id, 'metadata.ts'), 'utf8')))
      for (const id of unlisted) rmSync(resolve(dist, 'demos', id), { recursive: true, force: true })
      const demos = demoIds.filter((id) => !unlisted.includes(id)).map((id) => `playground/${id}`)
      mkdirSync(resolve(dist, 'playground'), { recursive: true })
      for (const route of [...STATIC_ROUTES, ...demos]) copyFileSync(index, resolve(dist, `${route}.html`))
      // `/playground` is also a folder (it holds the demo pages), which Pages may answer first.
      copyFileSync(index, resolve(dist, 'playground/index.html'))
    },
  }
}

// The published site may talk to its own origin only. This is enforced in the browser, so a
// dependency that phones home (e.g. usage metrics inside a wasm runtime) is blocked even if
// nobody notices it. Build-only: the dev server needs inline scripts and a websocket.
const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "media-src 'self' blob:",
  "font-src 'self' data:",
  "connect-src 'self' data: blob:",
  "worker-src 'self' blob:",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'none'",
].join('; ')

function contentSecurityPolicy(): Plugin {
  return {
    name: 'orimiru-csp',
    apply: 'build',
    transformIndexHtml: (html) => html.replace('<meta charset="UTF-8" />', `<meta charset="UTF-8" />\n    <meta http-equiv="Content-Security-Policy" content="${CSP}" />`),
  }
}

// ORIMIRU_OUT_DIR lets parallel e2e runs build into separate folders.
const outDir = process.env.ORIMIRU_OUT_DIR ?? 'dist'

// ORIMIRU_BASE: "/" locally, "/<repo>/" on GitHub Pages project sites.
const base = process.env.ORIMIRU_BASE ?? '/'

export default defineConfig({
  base,
  build: { outDir },
  plugins: [react(), tailwindcss(), contentSecurityPolicy(), spaFallback()],
  resolve: { alias: { '@': resolve(import.meta.dirname, 'src') } },
  server: { host: '127.0.0.1', port: 5173 },
  preview: { host: '127.0.0.1', port: 4173 },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    css: false,
  },
})
