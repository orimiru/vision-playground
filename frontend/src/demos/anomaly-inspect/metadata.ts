import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'anomaly-inspect',
  order: 5,
  category: 'detection',
  tags: ['inspection', 'anomaly-detection', 'quality'],
  technologies: ['DINOv2', 'Patch memory bank', 'Nearest neighbour', 'Canvas', 'ONNX Runtime Web'],
  inferenceModes: ['precomputed', 'interactive', 'on-device'],
  thumbnail: 'demos/anomaly-inspect/chewinggum/card.webp',
  sampleOrder: ['chewinggum', 'pcb4', 'capsules', 'cashew'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.1.0',
}

export default metadata
