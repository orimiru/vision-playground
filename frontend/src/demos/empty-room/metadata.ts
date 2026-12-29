import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'empty-room',
  order: 3,
  category: 'generative',
  tags: ['inpainting', 'object removal', 'segmentation'],
  technologies: ['Grounding DINO', 'SAM 2.1', 'LaMa', 'Shadow heuristic', 'Canvas compositing'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/empty-room/living-room/thumb.webp',
  sampleOrder: ['living-room', 'bedroom', 'office'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
