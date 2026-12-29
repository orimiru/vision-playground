import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'load-rate',
  order: 5,
  category: 'geometry',
  tags: ['logistics', 'load-factor', 'fill-rate', 'depth-camera', 'height-map', 'volume'],
  technologies: ['RGB-D', 'Height Map', 'Camera Calibration (PnP)', 'RANSAC', 'SAM 2.1', 'Three.js'],
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/load-rate/truck-mid/thumb.webp',
  sampleOrder: ['truck-mid', 'cage-full', 'pallet-low', 'truck-low'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
