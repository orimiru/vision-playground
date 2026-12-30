import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'room-3d',
  order: 15,
  category: 'geometry',
  tags: ['3d-reconstruction', 'gaussian-splatting', 'rgb-d', 'multi-view', 'digital-twin'],
  technologies: ['3D Gaussian Splatting', 'gsplat', 'RGB-D', 'Three.js', 'WebGL2'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/room-3d/room/thumb.webp',
  sampleOrder: ['room', 'desk', 'office'],
  hasSamples: true,
  status: 'beta',
  supportedDevices: ['mobile', 'desktop'],
  version: '0.1.0',
}

export default metadata
