import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'motion-coach',
  order: 16,
  category: 'human',
  tags: ['pose', 'video', 'ergonomics', 'fitness', 'camera'],
  technologies: ['ViTPose+', 'RT-DETR', 'MediaPipe Pose Landmarker', 'WebAssembly', 'Canvas 2D'],
  // Sample analysis: keypoints computed in advance, replayed; angles/reps/tempo computed in
  // the browser from them. Live camera: a smaller model runs in the visitor's browser.
  inferenceModes: ['precomputed', 'interactive', 'on-device'],
  thumbnail: 'demos/motion-coach/lunge/poster.webp',
  sampleOrder: ['lunge', 'lift', 'overhead-press'],
  hasSamples: true,
  status: 'beta', // the live-camera mode has not been checked on a real iPhone
  supportedDevices: ['mobile', 'desktop'],
  version: '0.2.0',
}

export default metadata
