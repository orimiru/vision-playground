import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'video-manual',
  order: 17,
  category: 'video',
  tags: ['video', 'manual', 'procedure', 'vision-language'],
  technologies: ['Qwen3.5 (vision-language)', 'DINOv2', 'HTML5 Video', 'SVG'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/video-manual/laptop-service/thumb.webp',
  sampleOrder: ['laptop-service', 'gel-loading'],
  hasSamples: true,
  status: 'beta', // generated step text is draft quality (see docs/demos/video-manual.md)
  // Held back from the published site until footage that gives a presentable result is ready
  // (owner's decision, 2026-12-31; docs/TASKS.md P1-13). Delete this line to publish it again.
  unlisted: true,
  supportedDevices: ['mobile', 'desktop'],
  version: '2.0.0',
}

export default metadata
