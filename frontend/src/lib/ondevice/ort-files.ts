/**
 * The self-hosted ONNX Runtime Web binary.
 *
 * The file is not checked in: the `?url` import makes the build copy it from the pinned npm
 * package into the site's own `assets/` folder under a content-hashed name, so it is always
 * served from this origin and can never drift from the JavaScript half of the runtime.
 * (The runtime's bundle references the same file, so Vite would emit it anyway; a second
 * copy under public/ would ship 14.8 MB twice.) Its licence texts are in
 * frontend/public/ondevice/ort/.
 *
 * After changing the onnxruntime-web version in package.json, update the three constants
 * below — ort-files.test.ts fails and prints the new values until they match the package —
 * and refresh the licence texts from the matching upstream tag (docs/ONDEVICE.md).
 */
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'

export const ORT_VERSION = '1.31.1'

export const ORT_WASM = {
  url: wasmUrl,
  bytes: 14_848_852,
  sha256: '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d',
} as const
