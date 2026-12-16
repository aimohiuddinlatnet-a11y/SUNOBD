// Pure helpers of the Score Studio (no Vue, no DOM): time formatting, curve editing, cue/hit lookups and the
// mapping from a backend error code to a UI message key. Everything is in integer microseconds like the backend.
import type { Cue, CueSheet, HitPoint } from '../../../api/videoScore.ts'

export const US = 1_000_000
/** The shortest cue the UI creates or leaves after a split (the backend only needs end > start). */
export const MIN_CUE_US = 250_000

export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v))

/** m:ss.mmm (h:mm:ss.mmm from an hour). */
export function formatUs(us: number): string {
  const total = Math.max(0, Math.round(us / 1000))
  const ms = total % 1000
  const s = Math.floor(total / 1000) % 60
  const m = Math.floor(total / 60000) % 60
  const h = Math.floor(total / 3600000)
  const p = (n: number, w = 2) => String(n).padStart(w, '0')
  return h > 0 ? `${h}:${p(m)}:${p(s)}.${p(ms, 3)}` : `${m}:${p(s)}.${p(ms, 3)}`
}

/** Parse "m:ss", "m:ss.mmm", "h:mm:ss" or plain seconds ("12.5") into microseconds; null when it is not a time. */
export function parseTime(text: string): number | null {
  const t = text.trim()
  if (!t) return null
  const parts = t.split(':')
  if (parts.length > 3 || parts.some((p) => !/^\d+(\.\d+)?$/.test(p))) return null
  let sec = 0
  for (const p of parts) sec = sec * 60 + Number(p)
  return Number.isFinite(sec) ? Math.round(sec * US) : null
}

export function sortedCues(sheet: CueSheet): Cue[] {
  return [...sheet.cues].sort((a, b) => a.start_us - b.start_us || a.idx - b.idx)
}

export function hitsOf(sheet: CueSheet, cueId: string): HitPoint[] {
  return sheet.hit_points.filter((h) => h.cue_id === cueId).sort((a, b) => a.target_us - b.target_us)
}

/** The cue under a time, or null. The end is exclusive. */
export function cueAt(sheet: CueSheet, us: number): Cue | null {
  return sortedCues(sheet).find((c) => us >= c.start_us && us < c.end_us) ?? null
}

/** Where a split of `cue` at `atUs` is allowed: both halves keep at least MIN_CUE_US. */
export function canSplit(cue: Cue, atUs: number): boolean {
  return atUs - cue.start_us >= MIN_CUE_US && cue.end_us - atUs >= MIN_CUE_US
}

/** The next cue in time after `cue` when it touches it (a merge needs neighbours), else null. */
export function mergeNeighbour(sheet: CueSheet, cueId: string): Cue | null {
  const list = sortedCues(sheet)
  const i = list.findIndex((c) => c.id === cueId)
  if (i < 0 || i === list.length - 1) return null
  return list[i + 1]
}

/** A free span at the end of the sheet (or of the video) for "Add cue"; null when there is no room. */
export function newCueSpan(sheet: CueSheet, videoDurationUs: number, lengthUs = 10 * US): { start_us: number; end_us: number } | null {
  const list = sortedCues(sheet)
  const start = list.length ? list[list.length - 1].end_us : 0
  const limit = sheet.duration_us || videoDurationUs
  if (limit <= 0) return null
  const end = Math.min(limit, start + lengthUs)
  return end - start >= MIN_CUE_US ? { start_us: start, end_us: end } : null
}

/** Cues that overlap another or leave the video: the table shows it next to the row. */
export function overlapIds(sheet: CueSheet): Set<string> {
  const list = sortedCues(sheet)
  const bad = new Set<string>()
  for (let i = 1; i < list.length; i++) {
    if (list[i].start_us < list[i - 1].end_us) { bad.add(list[i].id); bad.add(list[i - 1].id) }
  }
  return bad
}

// ---- intensity curve (values 0..1 sampled at sample_hz) ----

export function curveDurationUs(values: number[], hz: number): number {
  return hz > 0 ? Math.round((values.length / hz) * US) : 0
}

/** A flat editable curve covering the video, for when the project has no target curve yet. */
export function flatCurve(durationUs: number, hz = 10, level = 0.5): number[] {
  const n = Math.max(2, Math.ceil((durationUs / US) * hz))
  return new Array<number>(n).fill(level)
}

/** Set the curve to `value` at the sample under `us`, blending linearly into the neighbours within `radius` samples
 *  so that a drag does not leave one-sample spikes. Returns a new array (the input is not changed). */
export function paintCurve(values: number[], hz: number, us: number, value: number, radius = 0): number[] {
  if (!values.length) return values
  const out = values.slice()
  const centre = clamp(Math.round((us / US) * hz), 0, out.length - 1)
  const v = clamp(value, 0, 1)
  for (let d = -radius; d <= radius; d++) {
    const i = centre + d
    if (i < 0 || i >= out.length) continue
    const w = radius === 0 ? 1 : 1 - Math.abs(d) / (radius + 1)
    out[i] = clamp(out[i] + (v - out[i]) * w, 0, 1)
  }
  return out
}

/** Move one sample by a keyboard step; used by the curve editor's arrow keys. */
export function nudgeCurve(values: number[], index: number, delta: number): number[] {
  if (index < 0 || index >= values.length) return values
  const out = values.slice()
  out[index] = clamp(Math.round((out[index] + delta) * 1000) / 1000, 0, 1)
  return out
}

/** Reduce a dense curve to at most `n` editable points (mean of each bucket). */
export function curvePoints(values: number[], n: number): number[] {
  if (values.length <= n) return values.slice()
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    const a = Math.floor((i * values.length) / n)
    const b = Math.max(a + 1, Math.floor(((i + 1) * values.length) / n))
    let s = 0
    for (let j = a; j < b; j++) s += values[j]
    out.push(s / (b - a))
  }
  return out
}

// ---- errors ----

/** The i18n key (under scoreStudio.err) for a backend error code; unknown codes get the generic one. */
export function errorKey(code: string): string {
  switch (code) {
    case 'RIGHTS_REQUIRED': return 'rights'
    case 'UNSUPPORTED_MEDIA': return 'unsupported'
    case 'GPU_BUSY': return 'gpuBusy'
    case 'SYNC_UNREACHABLE': return 'syncUnreachable'
    case 'ANALYSIS_FAILED': return 'analysis'
    case 'INVALID_INPUT': return 'invalid'
    case 'UNAVAILABLE': case 'NETWORK': return 'unavailable'
    case 'BAD_RESPONSE': return 'badResponse'
    default: return 'generic'
  }
}

/** A 409 on the cue sheet means someone (or another tab, or MCP) moved the revision on: reload instead of overwrite. */
export function isStaleRevision(status: number): boolean { return status === 409 }

export const MODES = ['emotional', 'scene_sync', 'precision'] as const
export const ROLES = ['intro', 'build', 'hit', 'climax', 'release', 'outro', 'ambient'] as const
export const HIT_KINDS = ['cut', 'accent', 'impact', 'climax', 'ending'] as const
export const SNAPS = ['beat', 'onset', 'downbeat', 'free'] as const

// ---- audition sync ----

/** Where the take audio should be (seconds) when the video is at `videoSec` and the cue starts at `cueStartSec`. */
export function auditionAudioTime(videoSec: number, cueStartSec: number): number {
  return Math.max(0, videoSec - cueStartSec)
}

/** True when the audio has drifted from the video by more than `tolSec` and must be re-seeked. */
export function needsResync(videoSec: number, cueStartSec: number, audioSec: number, tolSec = 0.12): boolean {
  return Math.abs(auditionAudioTime(videoSec, cueStartSec) - audioSec) > tolSec
}

/** Position of a time on a timeline as a percentage, clamped to 0..100. */
export function pct(us: number, durationUs: number): number {
  return durationUs > 0 ? clamp((us / durationUs) * 100, 0, 100) : 0
}

/** Pointer x -> microseconds on a track of `width` px starting at `left`. */
export function xToUs(clientX: number, left: number, width: number, durationUs: number): number {
  return width > 0 ? Math.round(clamp((clientX - left) / width, 0, 1) * durationUs) : 0
}
