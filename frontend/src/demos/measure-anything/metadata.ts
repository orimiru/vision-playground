import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'measure-anything',
  order: 11,
  category: 'geometry',
  tags: ['measurement', 'homography', 'rgb-d', 'point-cloud'],
  technologies: ['ArUco', 'Camera Calibration', 'Homography', 'RGB-D Back-projection', 'Three.js'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/measure-anything/planar-desk/thumb.webp',
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
