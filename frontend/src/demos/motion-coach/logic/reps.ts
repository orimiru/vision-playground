/**
 * Repetition counting as a two-state machine with hysteresis.
 *
 * A rep is one full cycle rest → active → rest. Two separated thresholds mean a signal
 * hovering around either one cannot toggle the state, and a threshold must stay crossed
 * for `minDwellMs` before the state changes, which rejects single-frame spikes.
 * Missing samples (joint not visible) freeze the machine: they never count and never
 * cancel a rep that is under way.
 */

export interface RepConfig {
  /** Cross this to enter the active phase. */
  enter: number
  /** Cross this (the other way) to return to rest and complete the rep. */
  exit: number
  /** How long a threshold must stay crossed before the phase changes. */
  minDwellMs: number
  /** Cycles shorter than this are treated as noise and not counted. */
  minRepMs: number
}

export type RepPhase = 'rest' | 'active'

export interface RepState {
  count: number
  phase: RepPhase
  /** 0–1: how far the signal is from the rest threshold toward the active one. */
  progress: number
}

/** Thresholds in degrees. Documented in docs/demos/motion-coach.md. */
export const ARM_RAISE: RepConfig = { enter: 135, exit: 115, minDwellMs: 80, minRepMs: 400 }
/** Active when the knee angle goes *below* `enter`; back to rest *above* `exit`. */
export const SQUAT: RepConfig = { enter: 110, exit: 140, minDwellMs: 80, minRepMs: 400 }

export class RepCounter {
  private count = 0
  private phase: RepPhase = 'rest'
  private pendingSince: number | null = null
  private activeSince = 0
  private progress = 0
  private readonly cfg: RepConfig
  /** +1 when the active phase is at larger values than rest, −1 otherwise. */
  private readonly dir: 1 | -1

  constructor(cfg: RepConfig) {
    if (cfg.enter === cfg.exit) throw new Error('RepCounter needs two different thresholds')
    this.cfg = cfg
    this.dir = cfg.enter > cfg.exit ? 1 : -1
  }

  update(value: number | null, tMs: number): RepState {
    if (value === null || !Number.isFinite(value)) {
      // Do not let a dwell timer span a gap in the data.
      this.pendingSince = null
      return this.state()
    }
    const { enter, exit, minDwellMs, minRepMs } = this.cfg
    this.progress = Math.min(1, Math.max(0, (value - exit) / (enter - exit)))
    const crossed = this.phase === 'rest' ? (value - enter) * this.dir >= 0 : (exit - value) * this.dir >= 0
    if (!crossed) {
      this.pendingSince = null
      return this.state()
    }
    if (this.pendingSince === null) this.pendingSince = tMs
    if (tMs - this.pendingSince < minDwellMs) return this.state()
    this.pendingSince = null
    if (this.phase === 'rest') {
      this.phase = 'active'
      this.activeSince = tMs
    } else {
      this.phase = 'rest'
      if (tMs - this.activeSince >= minRepMs) this.count++
    }
    return this.state()
  }

  reset(): void {
    this.count = 0
    this.phase = 'rest'
    this.pendingSince = null
    this.progress = 0
  }

  state(): RepState {
    return { count: this.count, phase: this.phase, progress: this.progress }
  }
}
