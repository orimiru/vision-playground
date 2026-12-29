#!/usr/bin/env node
// Minimal static server that behaves like GitHub Pages for a project site:
// files under <base>, `x.html` for `/x`, a redirect to the slash form for folders, and
// 404.html (with status 404) for anything else.
// Used by e2e so several runs can serve different build folders at once.
//   node scripts/serve-pages.mjs <dir> <port> [base=/vision-playground/]
import { createReadStream, existsSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, normalize, resolve } from 'node:path'

const [dir, port, base = '/vision-playground/'] = process.argv.slice(2)
const root = resolve(dir)
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.webp': 'image/webp', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.avif': 'image/avif', '.mp4': 'video/mp4', '.webm': 'video/webm', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary',
  '.txt': 'text/plain; charset=utf-8', '.csv': 'text/csv', '.onnx': 'application/octet-stream',
}

function send(req, res, file, status) {
  const size = statSync(file).size
  const type = TYPES[extname(file)] ?? 'application/octet-stream'
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '')
  if (range && status === 200) {
    // Safari requires byte-range support to play video.
    const start = range[1] ? Number(range[1]) : 0
    const end = range[2] ? Math.min(Number(range[2]), size - 1) : size - 1
    res.writeHead(206, { 'Content-Type': type, 'Content-Range': `bytes ${start}-${end}/${size}`, 'Content-Length': end - start + 1, 'Accept-Ranges': 'bytes' })
    createReadStream(file, { start, end }).pipe(res)
  } else {
    res.writeHead(status, { 'Content-Type': type, 'Content-Length': size, 'Accept-Ranges': 'bytes' })
    if (req.method === 'HEAD') res.end()
    else createReadStream(file).pipe(res)
  }
}

createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname)
  if (path.startsWith(base)) {
    let file = join(root, normalize(path.slice(base.length)))
    if (file.startsWith(root)) {
      if (existsSync(file) && statSync(file).isDirectory()) {
        // Like Pages: a folder without the trailing slash redirects to the slash form.
        if (!path.endsWith('/')) return res.writeHead(301, { Location: `${path}/${new URL(req.url, 'http://x').search}` }).end()
        file = join(file, 'index.html')
      } else if (!existsSync(file) && existsSync(`${file}.html`)) file = `${file}.html` // /about → about.html
      if (existsSync(file)) return send(req, res, file, 200)
    }
  }
  const fallback = join(root, '404.html')
  if (existsSync(fallback)) return send(req, res, fallback, 404)
  res.writeHead(404).end('not found')
}).listen(Number(port), '127.0.0.1', () => console.log(`serving ${root} at http://127.0.0.1:${port}${base}`))
