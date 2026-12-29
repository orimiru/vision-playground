import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'change-detection',
  order: 12,
  category: 'detection',
  tags: ['change detection', 'registration', 'inspection'],
  technologies: ['SIFT', 'RANSAC Homography', 'Photometric Normalization', 'DINOv2', 'Connected Components', 'Canvas'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/change-detection/shelf/thumb.webp',
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
