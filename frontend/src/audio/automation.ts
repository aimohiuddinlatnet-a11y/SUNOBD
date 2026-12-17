/**
 * Automation lanes (DAW-020, STU-027): a lane's volume, pan, EQ and filter cutoff drawn, recorded or MIDI-learned as
 * points over the timeline. The points live in the project (`lane.automation`), so they are saved, undone and copied
 * with it. Playback and export go through the one function below (`scheduleGraphAutomation`, called by
 * timelineEngine.scheduleTimeline for both the live transport and the offline render), so what is heard is what is
 * exported.
 */
import type { BuiltChannel } from './mixerEngine.ts'
import type { ChannelSettings } from './mixerEngine.ts'

export type AutoParamId = 'volume' | 'pan' | 'eqLow' | 'eqMid' | 'eqHigh' | 'filterFreq'

export interface AutoParamInfo {
  id: AutoParamId
  label: string
  min: number
  max: number
  default: number
  /** Interpolated and mapped on a log scale (a cutoff in Hz). */
  log?: boolean
  unit: string
}

export const AUTO_PARAMS: readonly AutoParamInfo[] = [
  { id: 'volume', label: 'Volume', min: 0, max: 1.5, default: 1, unit: '' },
  { id: 'pan', label: 'Pan', min: -1, max: 1, default: 0, unit: '' },
  { id: 'eqLow', label: 'EQ low', min: -12, max: 12, default: 0, unit: 'dB' },
  { id: 'eqMid', label: 'EQ mid', min: -12, max: 12, default: 0, unit: 'dB' },
  { id: 'eqHigh', label: 'EQ high', min: -12, max: 12, default: 0, unit: 'dB' },
  { id: 'filterFreq', label: 'Filter cutoff', min: 40, max: 22000, default: 22000, log: true, unit: 'Hz' },
]

export function paramInfo(id: AutoParamId): AutoParamInfo {
  return AUTO_PARAMS.find((p) => p.id === id) ?? AUTO_PARAMS[0]
}
export function isAutoParam(x: unknown): x is AutoParamId {
  return AUTO_PARAMS.some((p) => p.id === x)
}

export interface AutoPoint { t: number; v: number }
export interface AutomationLane {
  param: AutoParamId
  points: AutoPoint[]
  /** false = kept but not played. Missing = on. */
  enabled?: boolean
}

export function clampParam(id: AutoParamId, v: number): number {
  const p = paramInfo(id)
  return Math.max(p.min, Math.min(p.max, Number.isFinite(v) ? v : p.default))
}

/** 0..1 position of a value on its parameter's scale (the drawing's vertical axis, a controller's range). */
export function toUnit(id: AutoParamId, v: number): number {
  const p = paramInfo(id)
  const x = clampParam(id, v)
  return p.log ? Math.log(x / p.min) / Math.log(p.max / p.min) : (x - p.min) / (p.max - p.min)
}
export function fromUnit(id: AutoParamId, u: number): number {
  const p = paramInfo(id)
  const k = Math.max(0, Math.min(1, u))
  return p.log ? p.min * Math.pow(p.max / p.min, k) : p.min + k * (p.max - p.min)
}

/** The lane's setting for a parameter, and a settings object with that parameter set (a copy). */
export function settingValue(s: ChannelSettings, id: AutoParamId): number {
  switch (id) {
    case 'volume': return s.volume
    case 'pan': return s.pan
    case 'eqLow': return s.eq.low
    case 'eqMid': return s.eq.mid
    case 'eqHigh': return s.eq.high
    case 'filterFreq': return s.filter.enabled ? s.filter.frequency : paramInfo('filterFreq').default
  }
}
export function withSetting(s: ChannelSettings, id: AutoParamId, v: number): ChannelSettings {
  const x = clampParam(id, v)
  switch (id) {
    case 'volume': return { ...s, volume: x }
    case 'pan': return { ...s, pan: x }
    case 'eqLow': return { ...s, eq: { ...s.eq, low: x } }
    case 'eqMid': return { ...s, eq: { ...s.eq, mid: x } }
    case 'eqHigh': return { ...s, eq: { ...s.eq, high: x } }
    case 'filterFreq': return { ...s, filter: { ...s.filter, enabled: x < 21999, type: 'lowpass', frequency: x } }
  }
}

// ---- points ----

/** The value at time t: linear between points (log for a cutoff), held before the first and after the last. */
export function valueAt(points: readonly AutoPoint[], t: number, id: AutoParamId): number {
  const p = paramInfo(id)
  if (!points.length) return p.default
  if (t <= points[0].t) return points[0].v
  const last = points[points.length - 1]
  if (t >= last.t) return last.v
  let lo = 0
  let hi = points.length - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (points[mid].t <= t) lo = mid
    else hi = mid
  }
  const a = points[lo]
  const b = points[hi]
  const k = b.t === a.t ? 1 : (t - a.t) / (b.t - a.t)
  if (p.log && a.v > 0 && b.v > 0) return a.v * Math.pow(b.v / a.v, k)
  return a.v + (b.v - a.v) * k
}

/** Two points closer than this in time are one (a drag over a point moves it instead of stacking). */
export const POINT_EPS = 0.001

export function sortPoints(points: readonly AutoPoint[]): AutoPoint[] {
  return [...points].sort((a, b) => a.t - b.t)
}

/** A copy with a point at t (replacing one within POINT_EPS), kept sorted. */
export function insertPoint(points: readonly AutoPoint[], id: AutoParamId, t: number, v: number): AutoPoint[] {
  const at = Math.max(0, t)
  const out = points.filter((p) => Math.abs(p.t - at) > POINT_EPS)
  out.push({ t: at, v: clampParam(id, v) })
  return sortPoints(out)
}
export function removePoint(points: readonly AutoPoint[], index: number): AutoPoint[] {
  return points.filter((_, i) => i !== index)
}
/** A copy with point `index` moved to (t, v), staying between its neighbours in time. */
export function movePoint(points: readonly AutoPoint[], id: AutoParamId, index: number, t: number, v: number): AutoPoint[] {
  if (index < 0 || index >= points.length) return [...points]
  const lo = index > 0 ? points[index - 1].t + POINT_EPS : 0
  const hi = index < points.length - 1 ? points[index + 1].t - POINT_EPS : Infinity
  const out = points.map((p) => ({ ...p }))
  out[index] = { t: Math.min(hi, Math.max(lo, t)), v: clampParam(id, v) }
  return out
}

/** Drops points that a straight line between their neighbours reproduces within `tol` (in 0..1 of the range). */
export function simplify(points: readonly AutoPoint[], id: AutoParamId, tol = 0.004): AutoPoint[] {
  if (points.length <= 2) return points.map((p) => ({ ...p }))
  const out: AutoPoint[] = [{ ...points[0] }]
  let anchor = 0
  for (let i = 1; i < points.length - 1; i++) {
    // is every point between the anchor and i+1 within tol of the line anchor -> i+1?
    let ok = true
    for (let j = anchor + 1; j <= i; j++) {
      const line = valueAt([points[anchor], points[i + 1]], points[j].t, id)
      if (Math.abs(toUnit(id, line) - toUnit(id, points[j].v)) > tol) { ok = false; break }
    }
    if (!ok) { out.push({ ...points[i] }); anchor = i }
  }
  out.push({ ...points[points.length - 1] })
  return out
}

/**
 * Recorded points replace what the lane had in [from, to]: the old points inside are dropped, the edges keep their
 * values (a point is put at each edge at the old curve's value so the curve outside the pass is unchanged).
 */
export function mergeRecorded(existing: readonly AutoPoint[], recorded: readonly AutoPoint[], id: AutoParamId, from: number, to: number): AutoPoint[] {
  if (!recorded.length) return existing.map((p) => ({ ...p }))
  const keep = existing.filter((p) => p.t < from - POINT_EPS || p.t > to + POINT_EPS)
  const edge: AutoPoint[] = []
  if (existing.length && from > 0) edge.push({ t: Math.max(0, from - 0.005), v: valueAt(existing, from - 0.005, id) })
  if (existing.length) edge.push({ t: to + 0.005, v: valueAt(existing, to + 0.005, id) })
  let out = keep
  for (const p of [...edge.filter((e) => !keep.some((k) => Math.abs(k.t - e.t) <= POINT_EPS)), ...recorded]) out = insertPoint(out, id, p.t, p.v)
  return simplify(out, id)
}

/** Reads a stored automation list safely (an odd shape is dropped, points sorted and clamped). */
export function normalizeAutomation(raw: unknown): AutomationLane[] {
  if (!Array.isArray(raw)) return []
  const seen = new Set<string>()
  const out: AutomationLane[] = []
  for (const r of raw) {
    if (!r || typeof r !== 'object') continue
    const o = r as Record<string, unknown>
    if (!isAutoParam(o.param) || seen.has(o.param)) continue
    seen.add(o.param)
    const pts = (Array.isArray(o.points) ? o.points : [])
      .filter((p): p is { t: number; v: number } => !!p && typeof p === 'object' && Number.isFinite((p as AutoPoint).t) && Number.isFinite((p as AutoPoint).v))
      .map((p) => ({ t: Math.max(0, p.t), v: clampParam(o.param as AutoParamId, p.v) }))
    out.push({ param: o.param, points: sortPoints(pts), ...(o.enabled === false ? { enabled: false } : {}) })
  }
  return out
}

/** The values of a curve every `stepSec` over [from, to] (the check that a rendered file follows the drawing). */
export function sampleCurve(points: readonly AutoPoint[], id: AutoParamId, from: number, to: number, stepSec: number): AutoPoint[] {
  const out: AutoPoint[] = []
  for (let t = from; t <= to + 1e-9; t += stepSec) out.push({ t, v: valueAt(points, t, id) })
  return out
}

// ---- recording ----

/** Points of a parameter being moved while the transport plays. */
export class AutomationRecorder {
  points: AutoPoint[] = []
  from = Infinity
  to = -Infinity
  readonly param: AutoParamId
  private readonly minDt: number
  constructor(param: AutoParamId, minDt = 0.02) { this.param = param; this.minDt = minDt }
  push(t: number, v: number): void {
    const last = this.points[this.points.length - 1]
    if (last && t - last.t < this.minDt) { if (t >= last.t) last.v = clampParam(this.param, v); return }
    this.points.push({ t: Math.max(0, t), v: clampParam(this.param, v) })
    this.from = Math.min(this.from, t)
    this.to = Math.max(this.to, t)
  }
  get count(): number { return this.points.length }
  /** The thinned points. */
  result(): AutoPoint[] { return simplify(sortPoints(this.points), this.param) }
}

/** Params being written right now, as `${laneId}:${param}`: their stored curve is not played while they are (the hand wins). */
export const writing = new Set<string>()

// ---- playback and export ----

/** What the engine needs per lane: the curves, and whether the lane is audible (mute/solo/zero volume still apply). */
export interface LaneAutomationSet {
  laneId: string
  audible: boolean
  curves: AutomationLane[]
}

/** Curves of a project's lanes (index = lane index), skipping disabled and empty ones and those being written. */
export function automationSets(
  lanes: readonly { id: string; settings: ChannelSettings; automation?: AutomationLane[] }[],
  gainOf: (s: ChannelSettings, anySolo: boolean) => number,
  /** A render plays every curve, also one that is being written at the moment. */
  ignoreWriting = false,
): LaneAutomationSet[] {
  const anySolo = lanes.some((l) => l.settings.solo)
  return lanes.map((l) => ({
    laneId: l.id,
    audible: gainOf(l.settings, anySolo) > 0,
    curves: (l.automation ?? []).filter((c) => c.enabled !== false && c.points.length > 0 && (ignoreWriting || !writing.has(`${l.id}:${c.param}`))),
  }))
}

export function hasAutomation(sets: readonly LaneAutomationSet[] | undefined): boolean {
  return !!sets && sets.some((s) => s.curves.length > 0)
}

function paramOf(ch: BuiltChannel, id: AutoParamId): AudioParam | null {
  switch (id) {
    case 'volume': return ch.volumeGain.gain
    case 'pan': return ch.panner ? ch.panner.pan : null
    case 'eqLow': return ch.eqLow.gain
    case 'eqMid': return ch.eqMid.gain
    case 'eqHigh': return ch.eqHigh.gain
    case 'filterFreq': return ch.filterNode.frequency
  }
}

/** Sub-steps of a ramp on a log scale (a linear ramp in Hz sounds wrong for a sweep). */
const LOG_STEPS = 8

/**
 * Puts one curve on an AudioParam for a pass that plays timeline [fromSec, untilSec) from context time `ctxStart`:
 * the value at `fromSec` at the start, a linear ramp to each point inside, and the value at the end.
 */
export function scheduleCurve(param: AudioParam, id: AutoParamId, points: readonly AutoPoint[], fromSec: number, untilSec: number, ctxStart: number, scale = 1): void {
  const info = paramInfo(id)
  const at = (t: number) => ctxStart + (t - fromSec)
  const v = (t: number) => clampParam(id, valueAt(points, t, id)) * scale
  const end = Number.isFinite(untilSec) ? untilSec : (points[points.length - 1]?.t ?? fromSec)
  try {
    param.cancelScheduledValues(ctxStart)
    param.setValueAtTime(v(fromSec), ctxStart)
    let prev = fromSec
    for (const p of points) {
      if (p.t <= fromSec) continue
      if (p.t >= end) break
      if (info.log) {
        for (let k = 1; k <= LOG_STEPS; k++) {
          const t = prev + ((p.t - prev) * k) / LOG_STEPS
          param.linearRampToValueAtTime(v(t), at(t))
        }
      } else param.linearRampToValueAtTime(v(p.t), at(p.t))
      prev = p.t
    }
    if (end > prev) {
      if (info.log) {
        for (let k = 1; k <= LOG_STEPS; k++) {
          const t = prev + ((end - prev) * k) / LOG_STEPS
          param.linearRampToValueAtTime(v(t), at(t))
        }
      } else param.linearRampToValueAtTime(v(end), at(end))
    }
  } catch { /* a param without automation support: the static value stays */ }
}

/**
 * The one scheduling both the transport and the offline render use. A muted or silenced lane keeps its zero volume
 * (the automation scales with 1 or 0), so mute/solo still win over a drawn volume.
 */
export function scheduleGraphAutomation(
  channels: readonly BuiltChannel[], sets: readonly LaneAutomationSet[] | undefined, fromSec: number, untilSec: number, ctxStart: number,
): AudioParam[] {
  const touched: AudioParam[] = []
  if (!sets) return touched
  sets.forEach((set, i) => {
    const ch = channels[i]
    if (!ch) return
    for (const curve of set.curves) {
      const param = paramOf(ch, curve.param)
      if (!param) continue
      scheduleCurve(param, curve.param, curve.points, fromSec, untilSec, ctxStart, curve.param === 'volume' && !set.audible ? 0 : 1)
      touched.push(param)
    }
  })
  return touched
}
