import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'find-anything',
  order: 11,
  category: 'detection',
  tags: ['search', 'open-vocabulary', 'multilingual', 'segmentation'],
  technologies: ['SAM 2.1', 'SigLIP 2', 'Image-Text Embeddings', 'Sigmoid Calibration', 'PCA', 'Canvas'],
  // The text encoder does not run in the browser: only precomputed words can be searched.
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/find-anything/tool-wall/thumb.webp',
  sampleOrder: ['tool-wall', 'kitchen', 'office', 'work-desk'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
