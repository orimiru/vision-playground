/** Time-aware smoothing and frame-rate measurement. Pure — callers pass timestamps in. */

/**
 * Exponential smoothing whose strength does not depend on the frame rate:
 * after `tauMs` the output has covered ~63 % of a step change.
 * A null input (joint not visible) is bridged with the last value for `holdMs`,
 * then the output becomes null and the next valid sample restarts the filter.
 */
export class Smoother {
  private value: number | null = null
  private lastT = 0
  private lastValidT = 0
  private readonly tauMs: number
  private readonly holdMs: number

  constructor(tauMs = 120, holdMs = 400) {
    this.tauMs = tauMs
    this.holdMs = holdMs
  }

  update(sample: number | null, tMs: number): number | null {
    if (sample === null || !Number.isFinite(sample)) {
      if (this.value !== null && tMs - this.lastValidT > this.holdMs) this.value = null
      return this.value
    }
    if (this.value === null) {
      this.value = sample
    } else {
      const dt = Math.max(0, tMs - this.lastT)
      const alpha = this.tauMs <= 0 ? 1 : 1 - Math.exp(-dt / this.tauMs)
      this.value += alpha * (sample - this.value)
    }
    this.lastT = tMs
    this.lastValidT = tMs
    return this.value
  }

  reset(): void {
    this.value = null
  }
}

/** Frames per second over a sliding time window. */
export class FpsMeter {
  private times: number[] = []
  private readonly windowMs: number

  constructor(windowMs = 1000) {
    this.windowMs = windowMs
  }

  /** Record a processed frame; returns the current rate. */
  tick(tMs: number): number {
    this.times.push(tMs)
    this.trim(tMs)
    return this.fps()
  }

  fps(): number {
    const n = this.times.length
    if (n < 2) return 0
    const span = this.times[n - 1]! - this.times[0]!
    return span > 0 ? ((n - 1) * 1000) / span : 0
  }

  reset(): void {
    this.times = []
  }

  private trim(tMs: number): void {
    let i = 0
    while (i < this.times.length && tMs - this.times[i]! > this.windowMs) i++
    if (i) this.times.splice(0, i)
  }
}

export interface SeriesPoint {
  t: number
  left: number | null
  right: number | null
}

/** Append and drop points older than `windowMs` (mutates and returns `series`). */
export function pushSeries(series: SeriesPoint[], point: SeriesPoint, windowMs: number): SeriesPoint[] {
  // A clock that jumped backwards (should not happen) would corrupt the plot: restart.
  if (series.length && point.t < series[series.length - 1]!.t) series.length = 0
  series.push(point)
  let i = 0
  while (i < series.length && point.t - series[i]!.t > windowMs) i++
  if (i) series.splice(0, i)
  return series
}
