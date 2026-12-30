import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'product-studio',
  order: 7,
  category: 'generative',
  tags: ['background-removal', 'matting', 'e-commerce', 'compositing'],
  technologies: ['BiRefNet', 'Alpha Matting', 'Foreground Estimation', 'Canvas 2D', 'U²-Netp', 'ONNX Runtime Web'],
  inferenceModes: ['precomputed', 'interactive', 'on-device'],
  thumbnail: 'demos/product-studio/sneakers/thumb.webp',
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.1.0',
}

export default metadata
