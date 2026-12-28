# 0005 — Raw typed binaries described by the manifest

- **Status:** accepted (2026-12-28)
- **Context:** Demos ship embeddings, depth maps, point clouds and masks to phones over slow links.
- **Options:** (a) JSON arrays; (b) `.npy`/`.npz`; (c) raw little-endian typed arrays with dtype/shape in the manifest; (d) images as carriers (PNG-packed data).
- **Decision:** (c) for numeric arrays (float16 for embeddings), WebP/PNG for anything that is naturally an image, compact JSON for small structured data (polygons instead of per-pixel masks where shapes allow).
- **Why:** a `fetch().arrayBuffer()` maps straight onto a typed array with no parser; float16 halves embeddings with no visible effect on cosine similarity; the manifest already has to describe shapes and units for cross-language safety.
- **Trade-offs:** no self-description inside the file (the manifest is mandatory); float16 needs a small decoder in JS; polygons drop mask holes.
- **Revisit when:** arrays get large enough to need chunked/streamed loading or quantization (PCA + int8).
