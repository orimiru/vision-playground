import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'count-anything',
  order: 14,
  category: 'detection',
  tags: ['counting', 'segmentation', 'similarity'],
  technologies: ['SAM 2.1', 'DINOv2', 'Masked Average Pooling', 'Cosine Similarity', 'Canvas'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/count-anything/tools/thumb.webp',
  sampleOrder: ['tools', 'vegetable-stand'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
