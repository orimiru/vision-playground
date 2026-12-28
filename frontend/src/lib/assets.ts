/** Resolve a path under public/ against the deployment base (GitHub Pages subpath safe). */
export function publicUrl(path: string): string {
  return import.meta.env.BASE_URL + path.replace(/^\/+/, '')
}

export function demoAssetBase(demoId: string, sampleId?: string): string {
  return publicUrl(`demos/${demoId}/${sampleId ? `${sampleId}/` : ''}`)
}

export class AssetError extends Error {
  readonly url: string
  constructor(message: string, url: string) {
    super(message)
    this.name = 'AssetError'
    this.url = url
  }
}

async function fetchOk(url: string, signal?: AbortSignal): Promise<Response> {
  let res: Response
  try {
    res = await fetch(url, { signal })
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e
    throw new AssetError('network', url)
  }
  if (!res.ok) throw new AssetError(`http ${res.status}`, url)
  return res
}

export async function fetchJson(url: string, signal?: AbortSignal): Promise<unknown> {
  const res = await fetchOk(url, signal)
  try {
    return await res.json()
  } catch {
    // A static host answering with its HTML fallback lands here.
    throw new AssetError('invalid json', url)
  }
}

export async function fetchBinary(url: string, signal?: AbortSignal): Promise<ArrayBuffer> {
  return (await fetchOk(url, signal)).arrayBuffer()
}

export function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.decoding = 'async'
    img.onload = () => resolve(img)
    img.onerror = () => reject(new AssetError('image', url))
    img.src = url
  })
}
