import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'video-manual',
  order: 13,
  category: 'video',
  tags: ['video', 'manual', 'procedure', 'vision-language'],
  technologies: ['DINOv2', 'Change-point detection', 'Qwen3-VL', 'HTML5 Video', 'SVG'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/video-manual/syphon-coffee/thumb.webp',
  sampleOrder: ['syphon-coffee', 'chip-polishing', 'slicing-steak'],
  hasSamples: true,
  status: 'beta', // generated step text is draft quality (see docs/demos/video-manual.md)
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
