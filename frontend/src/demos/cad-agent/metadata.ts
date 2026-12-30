import type { DemoMetadata } from '@/types/demo'

const metadata: DemoMetadata = {
  id: 'cad-agent',
  order: 2,
  category: 'generative',
  tags: ['cad', 'parametric', 'ai-agent', 'step', '3d-printing'],
  technologies: ['SolidCraft', 'AI coding agent (Claude)', 'Parametric CAD', 'STEP', '3MF', 'glTF', 'Three.js'],
  // precomputed: the AI wrote the commands at development time; interactive: replay, variants and the viewer
  inferenceModes: ['precomputed', 'interactive'],
  thumbnail: 'demos/cad-agent/enclosure/thumb.webp',
  // most striking first (two bodies, 10 steps), then the real thread, then the simpler everyday parts
  sampleOrder: ['enclosure', 'hose-adapter', 'bracket', 'parts-tray'],
  hasSamples: true,
  status: 'ready',
  supportedDevices: ['mobile', 'desktop'],
  version: '1.0.0',
}

export default metadata
