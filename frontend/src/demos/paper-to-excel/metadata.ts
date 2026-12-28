import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'paper-to-excel',
  order: 6,
  category: 'document',
  tags: ['ocr', 'table', 'document', 'excel'],
  technologies: ['PP-OCRv5', 'PP-DocLayout', 'OpenCV', 'Homography', 'write-excel-file'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/paper-to-excel/invoice/thumb.webp',
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
