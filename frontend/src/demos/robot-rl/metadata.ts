import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'robot-rl',
  order: 12,
  category: 'geometry',
  tags: ['robot-arm', 'reinforcement-learning', 'simulation', 'physical-ai', 'learning-curve'],
  technologies: ['Reinforcement Learning', 'PPO', 'NVIDIA Isaac Sim', 'PhysX (GPU)', 'rsl_rl', 'Three.js'],
  inferenceModes: ['simulation', 'interactive'],
  thumbnail: 'demos/robot-rl/lift-cube/thumb.webp',
  sampleOrder: ['lift-cube'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
