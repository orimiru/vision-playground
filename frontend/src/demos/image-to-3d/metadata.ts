import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'image-to-3d',
  order: 3,
  category: 'generative',
  tags: ['3d-generation', 'mesh', 'single-image', 'glb'],
  technologies: ['TRELLIS', 'DINOv2', 'BiRefNet', 'FlexiCubes', 'Quadric Decimation', 'glTF', 'Three.js'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/image-to-3d/candelabrum/thumb.webp',
  // hardest-looking good result first; everyday objects (the business use cases) follow
  sampleOrder: ['candelabrum', 'microscope', 'toy-truck', 'teapot', 'armchair', 'shoe'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
