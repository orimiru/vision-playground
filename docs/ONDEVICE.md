# On-device AI ("try it with your own photo")

How to add a mode to a demo in which a small model runs in the visitor's browser on their own
photo. The precomputed samples stay the default; the on-device part is an addition that must
never break them. First user: Product Studio (`frontend/src/demos/product-studio/`,
`OwnPhotoPanel.tsx` + `ownPhoto.ts` — copy its shape).

Target: iPhone Safari from a QR code. WebGPU cannot be relied on and GitHub Pages cannot send
COOP/COEP headers, so the runtime is **ONNX Runtime Web, WebAssembly, one thread, in a Web
Worker**. Budget accordingly: ≈ 1 s per 320 × 320 U²-Netp run on a desktop CPU core.

## Pieces

| Piece | Where | What it does |
|---|---|---|
| `loadRuntime`, `downloadBytes`, `allCached`, `unsupportedReason` | `src/lib/ondevice/runtime.ts` | download + verify + cache, start the worker, create sessions, run |
| `useOnDevice(models)` | `src/lib/ondevice/useOnDevice.ts` | React state for the above; releases everything on unmount |
| `OnDeviceLoader`, `OnDeviceDiagnostics` | `src/components/OnDevice.tsx` | load button with the size, progress, localized errors; the diagnostics line |
| `PhotoInput` | `src/components/PhotoInput.tsx` | file picker, camera capture (`<input capture>`), drop zone, privacy line |
| `decodePhoto`, `readPixels`, `resample`, `rgbToCHW` | `src/lib/ondevice/image.ts` | EXIF-upright, size-capped canvas; OpenCV-compatible resampling; NCHW layout |
| `OnDeviceError` (`kind`) | `src/lib/ondevice/errors.ts` | `unsupported · notFound · network · stalled · integrity · blocked · runtime · photo` |
| worker | `src/lib/ondevice/worker.ts` | the only place `onnxruntime-web` is imported |
| strings | `src/i18n/locales/{ja,en}.json` → `ondevice.*` | shared copy (load, errors, photo, diagnostics) |

```tsx
// module constant — must be a stable object
export const MODELS = {
  det: { url: publicUrl('demos/<id>/models/det.onnx'), bytes: 4_700_000, sha256: '…' },
  rec: { url: publicUrl('demos/<id>/models/rec.onnx'), bytes: 16_000_000, sha256: '…' },
} as const

const od = useOnDevice(MODELS)             // nothing is fetched yet
<OnDeviceLoader state={od} />              // "Load the AI model (NN MB)" → progress → errors; renders nothing once ready
{od.status === 'ready' && <PhotoInput onPhoto={onPhoto} busy={busy} />}
<OnDeviceDiagnostics state={od} extra={['photo: 4032×3024→1024×768']} />

async function onPhoto(file: File) {
  const photo = await decodePhoto(file, 1024)          // upright, long side ≤ 1024; throws OnDeviceError('photo')
  const { data } = readPixels(photo.canvas)            // RGBA
  const rgb = resample(data, photo.width, photo.height, 4, 224, 224, 3)   // area average, RGB float 0–255
  const input = rgbToCHW(rgb, 224, 224, { mean: IMAGENET_MEAN, std: IMAGENET_STD })
  const io = od.runtime!.io.det                        // { inputs: string[], outputs: string[] }
  const { outputs, ms } = await od.runtime!.run('det', { [io.inputs[0]]: { type: 'float32', data: input, dims: [1, 3, 224, 224] } }, { outputs: [io.outputs[0]] })
  od.noteRun(ms)                                       // shows up on the diagnostics line
}                                                      // on failure: od.noteError(e)
```

- One worker holds every model of the demo (`run('det', …)`, `run('rec', …)`); runs are queued in
  order. Tensors are `{ type: 'float32' | 'int32' | 'int64' | 'uint8' | 'bool', data, dims }`.
  Output arrays are transferred back, not copied. Pass `outputs` to copy back only what you use.
- Dynamic input shapes work (each `run` passes its own `dims`); the session is created with
  `graphOptimizationLevel: 'all'`, execution provider `wasm`.
- Do the pre/post-processing in pure `.ts` functions over typed arrays and test them in Vitest
  against the Python reference (see `product-studio/matte.test.ts` and
  `fixtures/make_matte_fixtures.py`). `resample` matches `cv2.INTER_AREA` when shrinking and
  `cv2.INTER_LINEAR` when enlarging, so tensors are the same in every browser — do not let
  `drawImage` do the model-input resize.
- Post-processing on the page blocks it; keep it under a few hundred ms or move it to your own
  worker.

## What the runtime guarantees (and tests)

- **Nothing before the tap.** No model, runtime or worker request until `od.load()`; the button
  states the total size (`downloadBytes(models)`, runtime 14.8 MB + models). Unsupported
  browsers (no WebAssembly SIMD: Safari < 16.4; no Worker) are told so *before* any download.
- **Progress, stall timeout (20 s without a byte), size + SHA-256 check**, HTML-fallback
  detection (a static host answering 200 with its 404 page → `notFound`).
- **Cache Storage** (`orimiru-ondevice-v1`, key = URL + hash prefix): the second visit does not
  download; the button then reads "already on this device". Unavailable / quota → silently
  downloads again next time.
- **Same origin only.** The page downloads the files; the worker gets bytes and has `fetch`,
  `XMLHttpRequest`, `WebSocket` and `importScripts` replaced by refusers that report to the
  diagnostics line. ONNX Runtime Web 1.31.1 was checked (bundle inspection + e2e request log):
  it makes no network call of its own once it is given the `.wasm` bytes. The site CSP
  (`frontend/vite.config.ts`) already allows what is needed (`'wasm-unsafe-eval'`,
  `worker-src 'self' blob:`); it was not changed.
- **Release**: unmounting the component (leaving the page, switching sample) aborts a running
  download, releases the sessions and terminates the worker.
- **Photos**: decoded through `<img>` (EXIF orientation applied by the browser), drawn once
  into a canvas capped at `maxSide`; no full-size canvas exists at any time. A file the browser
  cannot decode (HEIC outside Safari, RAW, not an image) → `photo` error.

## Files to ship

- Models: `frontend/public/demos/<id>/models/<name>.onnx` + `LICENSE.txt` (upstream licence
  text) + `NOTICE.txt` (source URL, pinned revision, size, SHA-256, authors, modifications).
  They count towards the 40 MB per-demo budget of `make assets-check`. Everything under
  `frontend/public` must be tracked by git (`tests/test_published_assets_tracked.py`).
- The runtime binary is **not** checked in: `src/lib/ondevice/ort-files.ts` imports
  `onnxruntime-web/ort-wasm-simd-threaded.wasm?url`, so the build copies it from the pinned npm
  package into `assets/` (content-hashed, same origin). The runtime's own bundle references the
  same file, so a second copy under `public/` would ship 14.8 MB twice. Its licence texts are in
  `frontend/public/ondevice/ort/` (`LICENSE.txt`, `ThirdPartyNotices.txt`, `NOTICE.txt`).
- **Upgrading onnxruntime-web**: change the exact version in `frontend/package.json`,
  `npm install`, run Vitest — `src/lib/ondevice/ondevice.test.ts` fails and prints the new size
  and hash for `ort-files.ts` (also update `ORT_VERSION`) — then replace `LICENSE.txt` and
  `ThirdPartyNotices.txt` with the files at the upstream tag `v<version>` and update `NOTICE.txt`.

## Size budget

Runtime 14.85 MB (3.8 MB gzipped, shared by every demo and cached once) + your models. Keep a
demo's models ≲ 20 MB: on a phone the whole download is held in memory once (page) and then
transferred to the worker, and the session keeps its own copy of the weights. State the size
on the button — the shared loader does that from `bytes`.

Code size: `onnxruntime-web` (77 kB) is only in the worker chunk, fetched after the tap. The
shared loader/components live in the chunk of the demo that imports them, not in the main
bundle; only the `ondevice.*` strings (≈ 6 kB for both languages) are in the main bundle.

## Licence checklist (per model)

1. Download from the original source at a pinned revision; record URL, revision, size, SHA-256.
2. Read the licence at the source (model card *and* upstream repository); commercial use and
   redistribution must be allowed. Note the training data when its terms are stated.
3. Ship `LICENSE.txt` + `NOTICE.txt` beside the file.
4. Rows for `docs/MODEL_REGISTRY.md` and `docs/LICENSE_AUDIT.md`.

## Wording rules

- The mode carries the **On-device AI** badge (`<InferenceModeBadge mode="on-device" />`) and
  `inferenceModes` in `metadata.ts` gains `'on-device'`.
- Say: runs in your browser; the photo is not uploaded or stored (the shared privacy line
  under the buttons says this); a much smaller model than the one behind the prepared samples;
  what it works for and what it gets wrong, in plain words, *before* the load button.
- Never present the on-device result as equal to the precomputed one; mark the result where it
  is shown (Product Studio: a banner over the stage and a different footnote).
- Timings on real phones are unmeasured until someone measures them — say so.
- No hardware names, no "local PC" (AGENTS.md rule 11).
- ja + en for every string; tap targets ≥ 44 px; design at 390 px.

## Testing

- Vitest: pure pre/post-processing against Python fixtures; loader logic is covered in
  `src/lib/ondevice/ondevice.test.ts`.
- e2e (production build, `/vision-playground/` base, CSP; Chromium + WebKit):
  `e2e/ondevice-runtime.spec.ts` covers the shared runtime. In your demo's spec assert: nothing
  heavy is requested before the tap (`/\.wasm|\.onnx|\/worker-/`); the model's result on the
  repo's own sample inputs agrees with the published precomputed result within a stated range;
  failure paths (`page.route` → 404, never-answered request, corrupted body, bad image file).
  Helpers to copy: `loadOnDevice`, `cutOutOwn`, `iouAgainstPublished` in
  `e2e/product-studio.spec.ts`. Upload with
  `page.getByTestId('photo-file').setInputFiles({ name, mimeType, buffer })`.
- `E2E_PORT=4187 make e2e ARGS="<your>.spec ondevice-runtime.spec"`.
- Dev server: the first load of the worker makes Vite optimize `onnxruntime-web/wasm` and reload
  the page once; after that it works as in the build.

## Known limits / not verified

- **No real phone was used.** Playwright's WebKit build on Linux ran the model correctly, but
  memory limits, speed and Cache Storage behaviour of iOS Safari are unverified.
- Playwright's WebKit (ephemeral session) drops Cache Storage entries on reload, so "second
  visit after a reload uses the cache" is proven in Chromium only; in WebKit it is proven for
  in-app navigation.
- There is no main-thread fallback: a browser without module workers gets `unsupported` /
  `runtime`.
- One thread only. A model that needs > ~8 s per run on a desktop core is not usable here.

## Users so far

- **product-studio** — one model, one run per photo; the reference shape (`OwnPhotoPanel.tsx`, `ownPhoto.ts`).
- **paper-to-excel** — two models in one worker (det + rec, dynamic input shapes, ~65 sequential runs), extra verified files (dictionary) fetched with `fetchVerified`, and a demo-owned worker for heavy classical pre/post-processing (`cv.worker.ts`).
- **anomaly-inspect** — `PhotoInput` with `multiple` (one `onPhoto` call per file); a weightless ONNX graph loaded as a second "model" to run matrix work in the worker (`patch-search.onnx`).
