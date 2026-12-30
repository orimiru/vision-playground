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
  supportedDevices: ['mobile', 'desktop'],
  version: '2.0.0',
}

export default metadata
