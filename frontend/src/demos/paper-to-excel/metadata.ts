import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'paper-to-excel',
  order: 10,
  category: 'document',
  tags: ['ocr', 'table', 'document', 'excel'],
  technologies: ['PP-OCRv5', 'PP-DocLayout', 'OpenCV', 'Homography', 'ONNX Runtime Web', 'write-excel-file'],
  inferenceModes: ['precomputed', 'interactive', 'on-device'],
  thumbnail: 'demos/paper-to-excel/order-form/thumb.webp',
  sampleOrder: ['order-form', 'invoice', 'inventory'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
