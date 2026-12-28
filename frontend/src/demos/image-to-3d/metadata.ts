import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'image-to-3d',
  order: 10,
  category: 'generative',
  tags: ['3d-generation', 'mesh', 'single-image', 'glb'],
  technologies: ['TRELLIS', 'DINOv2', 'BiRefNet', 'FlexiCubes', 'Quadric Decimation', 'glTF', 'Three.js'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/image-to-3d/armchair/thumb.webp',
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
