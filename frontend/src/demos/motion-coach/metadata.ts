import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'motion-coach',
  order: 16,
  category: 'human',
  tags: ['pose', 'camera', 'real-time', 'fitness'],
  technologies: ['MediaPipe Pose Landmarker', 'WebAssembly', 'WebGL', 'getUserMedia', 'Canvas 2D'],
  // The model runs in the visitor's browser for both the sample clip and the live camera.
  inferenceModes: ['on-device'],
  thumbnail: 'demos/motion-coach/half-squat/poster.webp',
  hasSamples: true,
  status: 'beta', // until checked on a real iPhone
  supportedDevices: ['mobile', 'desktop'],
  version: '0.1.0',
}

export default metadata
