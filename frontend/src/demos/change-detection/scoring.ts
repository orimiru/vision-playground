import { boxIou } from './regions'
import type { Box, TruthItem } from './types'

/**
 * Scoring against the answer key. Mirrors pipelines/change-detection/cd_postprocess.py
 * (region_hits_part / score_regions) so the numbers on the page equal the offline ones.
 */
export const IOU_MATCH = 0.2
export const MAX_AREA_RATIO = 6

export function boxContains(b: Box, x: number, y: number, margin = 0): boolean {
  return x >= b[0] - margin && x <= b[0] + b[2] + margin && y >= b[1] - margin && y <= b[1] + b[3] + margin
}

/** A detected box counts for a truth box when they overlap enough, or its centre is inside and it is not vastly larger. */
export function regionHitsPart(region: Box, part: Box): boolean {
  if (boxIou(region, part) >= IOU_MATCH) return true
  const smallEnough = region[2] * region[3] <= MAX_AREA_RATIO * part[2] * part[3]
  return smallEnough && boxContains(part, region[0] + region[2] / 2, region[1] + region[3] / 2)
}

export interface Score {
  /** number of differences in the key (a moved object is one) */
  items: number
  found: string[]
  missed: string[]
  /** taps or detected regions that correspond to no difference */
  falseAlarms: number[]
}

function summarize(truth: TruthItem[], hit: Set<string>, falseAlarms: number[]): Score {
  return { items: truth.length, found: truth.filter((t) => hit.has(t.id)).map((t) => t.id), missed: truth.filter((t) => !hit.has(t.id)).map((t) => t.id), falseAlarms }
}

export function scoreRegions(regions: Box[], truth: TruthItem[]): Score {
  const hit = new Set<string>()
  const falseAlarms: number[] = []
  regions.forEach((r, i) => {
    let any = false
    for (const t of truth) {
      if (t.parts.some((p) => regionHitsPart(r, p.bbox))) {
        hit.add(t.id)
        any = true
      }
    }
    if (!any) falseAlarms.push(i)
  })
  return summarize(truth, hit, falseAlarms)
}

/** A tap finds a difference when it lands in (or within `margin` px of) one of its boxes. */
export function scoreTaps(taps: Array<[number, number]>, truth: TruthItem[], margin: number): Score {
  const hit = new Set<string>()
  const falseAlarms: number[] = []
  taps.forEach(([x, y], i) => {
    let any = false
    for (const t of truth) {
      if (t.parts.some((p) => boxContains(p.bbox, x, y, margin))) {
        hit.add(t.id)
        any = true
      }
    }
    if (!any) falseAlarms.push(i)
  })
  return summarize(truth, hit, falseAlarms)
}

/** Finger-sized tolerance around a truth box, in image pixels. */
export function tapMargin(imageWidth: number): number {
  return Math.max(12, imageWidth * 0.025)
}

export function formatTime(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}
