/// <reference types="vitest/config" />
import { copyFileSync } from 'node:fs'
import { resolve } from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

// GitHub Pages serves 404.html for unknown paths; shipping a copy of index.html
// there lets the SPA router handle deep links and reloads on a static host.
function spaFallback(): Plugin {
  return {
    name: 'orimiru-spa-fallback',
    apply: 'build',
    closeBundle() {
      const dist = resolve(import.meta.dirname, outDir)
      copyFileSync(resolve(dist, 'index.html'), resolve(dist, '404.html'))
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
