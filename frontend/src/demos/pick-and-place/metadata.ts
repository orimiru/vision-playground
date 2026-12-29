import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'pick-and-place',
  order: 11,
  category: 'geometry',
  tags: ['robot-arm', 'pick-and-place', 'depth-camera', 'point-cloud', 'simulation', 'physical-ai'],
  technologies: ['NVIDIA Isaac Sim', 'PhysX', 'RGB-D', 'Point Cloud', 'RANSAC', 'Inverse Kinematics', 'Three.js'],
  inferenceModes: ['simulation', 'interactive'],
  thumbnail: 'demos/pick-and-place/sort-by-color/thumb.webp',
  sampleOrder: ['sort-by-color', 'sort-by-size', 'mixed-shapes'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
