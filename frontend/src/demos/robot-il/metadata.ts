import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'robot-il',
  order: 13,
  category: 'geometry',
  tags: ['robot-arm', 'imitation-learning', 'behaviour-cloning', 'visuomotor-policy', 'simulation', 'physical-ai'],
  technologies: ['Imitation Learning', 'Behaviour Cloning', 'Action Chunking', 'PyTorch', 'NVIDIA Isaac Sim', 'PhysX', 'Three.js'],
  inferenceModes: ['simulation', 'interactive'],
  thumbnail: 'demos/robot-il/sort-cubes/thumb.webp',
  sampleOrder: ['sort-cubes'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
