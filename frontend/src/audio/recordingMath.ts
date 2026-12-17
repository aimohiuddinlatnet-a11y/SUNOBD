/**
 * Pure maths of audio recording (STU-013/014/015, DAW-008): count-in, which part of the continuous input capture is a
 * take, the roundtrip latency from a loopback click, feedback detection, and the WAV the take is saved as. No Web Audio
 * here, so every number can be tested in Node with synthetic signals.
 *
 * Time bases: "ctx" = AudioContext seconds, "frame" = ctx seconds * sampleRate (what the capture worklet stamps its
 * chunks with), "timeline" = project seconds.
 */

export const COUNT_IN_OPTIONS = [0, 1, 2, 4] as const
export type CountInBars = (typeof COUNT_IN_OPTIONS)[number]

/** A count-in length as the allowed 0 (off), 1, 2 or 4 bars; anything else falls back to 1 bar. */
export function clampCountIn(n: unknown): CountInBars {
  const v = Number(n)
  return (COUNT_IN_OPTIONS as readonly number[]).includes(v) ? (v as CountInBars) : 1
}

export const PRE_ROLL_OPTIONS = [0, 1, 2, 4] as const
/** A pre-roll in seconds: 0, 1, 2 or 4 (the transport starts that long before the punch-in point). */
export function clampPreRoll(n: unknown): number {
  const v = Number(n)
  return (PRE_ROLL_OPTIONS as readonly number[]).includes(v) ? v : 0
}

export function barSeconds(bpm: number, beatsPerBar = 4): number {
  return (beatsPerBar * 60) / (bpm > 0 ? bpm : 120)
}

/** The clicks of a count-in, relative to its first click; the first click of every bar is accented. */
export function countInClicks(bars: number, bpm: number, beatsPerBar = 4): { offsetSec: number; accent: boolean }[] {
  const beat = 60 / (bpm > 0 ? bpm : 120)
  const out: { offsetSec: number; accent: boolean }[] = []
  for (let i = 0; i < Math.max(0, Math.floor(bars)) * beatsPerBar; i++) out.push({ offsetSec: i * beat, accent: i % beatsPerBar === 0 })
  return out
}

export function countInSeconds(bars: number, bpm: number, beatsPerBar = 4): number {
  return Math.max(0, Math.floor(bars)) * barSeconds(bpm, beatsPerBar)
}

// ---- the capture ----

export interface CaptureChunk {
  /** The context frame of the chunk's first sample. */
  frame: number
  data: Float32Array
}

/**
 * Samples [startFrame, endFrame) out of the chunks (any order, may overlap or leave gaps: a gap is silence). The
 * result is exactly endFrame - startFrame long.
 */
export function assembleCapture(chunks: readonly CaptureChunk[], startFrame: number, endFrame: number): Float32Array {
  const s = Math.round(startFrame)
  const e = Math.round(endFrame)
  const out = new Float32Array(Math.max(0, e - s))
  for (const c of chunks) {
    const a = Math.max(s, c.frame)
    const b = Math.min(e, c.frame + c.data.length)
    if (b <= a) continue
    out.set(c.data.subarray(a - c.frame, b - c.frame), a - s)
  }
  return out
}

/** The last frame (exclusive) the chunks cover contiguously from `fromFrame`; used to wait for a take's tail. */
export function coveredUntil(chunks: readonly CaptureChunk[], fromFrame: number): number {
  const sorted = [...chunks].sort((a, b) => a.frame - b.frame)
  let at = fromFrame
  for (const c of sorted) {
    if (c.frame > at) break
    at = Math.max(at, c.frame + c.data.length)
  }
  return at
}

/**
 * The frame range of a take. `punchCtx` is the context time at which timeline second `from` is heard (the audio
 * clock's time of that sample; the output delay is part of `latencySec`); the player's sound reaches the capture
 * `latencySec` (the input/output roundtrip) after it was played, so that is where the take starts and ends.
 */
export function takeFrames(punchCtx: number, stopCtx: number, latencySec: number, sampleRate: number): { startFrame: number; endFrame: number } {
  const startFrame = Math.round((punchCtx + latencySec) * sampleRate)
  const endFrame = Math.max(startFrame, Math.round((stopCtx + latencySec) * sampleRate))
  return { startFrame, endFrame }
}

export interface LoopTake {
  index: number
  /** Timeline second the take's first sample belongs to. */
  timelineStart: number
  /** Context time (output side) the take starts and ends at. */
  startCtx: number
  endCtx: number
}

/**
 * Loop recording: the transport plays [loopStart, loopEnd) over and over, and every pass is one take. The first
 * pass starts at `from` (>= loopStart) and may be short; `punchCtx` is when `from` is heard; the last take ends at
 * `stopCtx`. Takes shorter than `minSec` (a stop right after a wrap) are dropped.
 */
export function loopTakes(from: number, loopStart: number, loopEnd: number, punchCtx: number, stopCtx: number, minSec = 0.05): LoopTake[] {
  const len = loopEnd - loopStart
  if (!(len > 0) || !(stopCtx > punchCtx)) return []
  const out: LoopTake[] = []
  let startCtx = punchCtx
  let t = Math.min(Math.max(from, loopStart), loopEnd)
  let index = 0
  while (startCtx < stopCtx) {
    const endCtx = Math.min(stopCtx, startCtx + (loopEnd - t))
    if (endCtx - startCtx >= minSec) out.push({ index: index++, timelineStart: t, startCtx, endCtx })
    startCtx += loopEnd - t
    t = loopStart
    if (out.length > 500) break
  }
  return out
}

// ---- latency calibration (STU-015) ----

/**
 * The first sample at which a recorded click starts: the first one above `rel` of the peak (rise to the peak is
 * quick for a click), then walked back to where the signal first left the noise floor. -1 when there is no click.
 */
export function detectOnset(data: Float32Array, rel = 0.3, minPeak = 0.01): number {
  let peak = 0
  for (let i = 0; i < data.length; i++) { const a = Math.abs(data[i]); if (a > peak) peak = a }
  if (peak < minPeak) return -1
  const hi = peak * rel
  let i = 0
  while (i < data.length && Math.abs(data[i]) < hi) i++
  if (i >= data.length) return -1
  const floor = peak * 0.05
  while (i > 0 && Math.abs(data[i - 1]) > floor) i--
  return i
}

export interface LatencyResult {
  /** Median roundtrip, seconds, or null when no click was heard. */
  latencySec: number | null
  /** Roundtrips of the single clicks that were heard. */
  samples: number[]
  /** max - min of the samples, seconds. */
  spreadSec: number
  /** Clicks played but not heard. */
  missed: number
  /** Why a result is not trusted: 'none' (nothing heard), 'unstable' (spread above 5 ms), '' when fine. */
  problem: '' | 'none' | 'unstable'
}

/**
 * Loopback measurement: a click was played at each of `clickCtx` (context seconds); `captured` holds the input
 * frames starting at `captureStartFrame`. Each click is looked for in the window [click, click + windowSec).
 */
export function measureLatency(captured: Float32Array, captureStartFrame: number, clickCtx: number[], sampleRate: number, windowSec = 0.5): LatencyResult {
  const samples: number[] = []
  let missed = 0
  for (const c of clickCtx) {
    const a = Math.round(c * sampleRate) - captureStartFrame
    const from = Math.max(0, a - Math.round(0.002 * sampleRate))
    const to = Math.min(captured.length, a + Math.round(windowSec * sampleRate))
    if (to <= from) { missed++; continue }
    const on = detectOnset(captured.subarray(from, to))
    if (on < 0) { missed++; continue }
    samples.push((captureStartFrame + from + on) / sampleRate - c)
  }
  if (!samples.length) return { latencySec: null, samples, spreadSec: 0, missed, problem: 'none' }
  const sorted = [...samples].sort((x, y) => x - y)
  const mid = sorted.length >> 1
  const median = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
  const spread = sorted[sorted.length - 1] - sorted[0]
  return { latencySec: Math.max(0, median), samples, spreadSec: spread, missed, problem: spread > 0.005 ? 'unstable' : '' }
}

/** The latency offset is kept per input device in the browser's storage (never sent anywhere). */
export const LATENCY_KEY = 'l23_input_latency_ms'
export interface KeyValueStore { getItem(k: string): string | null; setItem(k: string, v: string): void }

function readMap(store: KeyValueStore): Record<string, number> {
  try {
    const raw = JSON.parse(store.getItem(LATENCY_KEY) || '{}')
    return raw && typeof raw === 'object' ? raw : {}
  } catch { return {} }
}
export function readLatencyMs(store: KeyValueStore, deviceId: string): number | null {
  const v = readMap(store)[deviceId || 'default']
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1000 ? v : null
}
export function writeLatencyMs(store: KeyValueStore, deviceId: string, ms: number): void {
  const map = readMap(store)
  map[deviceId || 'default'] = Math.round(Math.max(0, Math.min(1000, ms)) * 100) / 100
  try { store.setItem(LATENCY_KEY, JSON.stringify(map)) } catch { /* storage blocked: the offset lasts this session */ }
}

// ---- feedback guard (STU-013) ----

/**
 * True when the monitored input is running away: block peaks (about 20 ms apart, newest last) stay at full scale, or
 * climb steadily to a loud level - the sound of a microphone hearing its own monitor. A clap or a loud note rises
 * and falls, so it does not trip this.
 */
export function detectFeedback(peaks: readonly number[], blocks = 40): boolean {
  if (peaks.length < blocks) return false
  const w = peaks.slice(-blocks)
  if (w.every((p) => p > 0.85)) return true
  const first = w.slice(0, 5).reduce((a, b) => a + b, 0) / 5
  const last = w.slice(-5).reduce((a, b) => a + b, 0) / 5
  let steady = 0
  for (let i = 1; i < w.length; i++) if (w[i] >= w[i - 1] * 0.97) steady++
  return last > 0.5 && last > first * 4 && steady / (w.length - 1) >= 0.85
}

/** An output device name that looks like headphones (a hint only; the user can always confirm by hand). */
export function looksLikeHeadphones(label: string): boolean {
  return /head(phone|set)|earbud|earphone|airpods|buds|in-ear|iem/i.test(label)
}

// ---- the saved file ----

export function peakOf(data: Float32Array): number {
  let p = 0
  for (let i = 0; i < data.length; i++) { const a = Math.abs(data[i]); if (a > p) p = a }
  return p
}

/** Mono 16-bit PCM WAV of the samples. */
export function pcmToWav(data: Float32Array, sampleRate: number): Blob {
  const dataSize = data.length * 2
  const buf = new ArrayBuffer(44 + dataSize)
  const v = new DataView(buf)
  const str = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  str(0, 'RIFF'); v.setUint32(4, 36 + dataSize, true); str(8, 'WAVE'); str(12, 'fmt ')
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true)
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  str(36, 'data'); v.setUint32(40, dataSize, true)
  for (let i = 0; i < data.length; i++) {
    const s = Math.max(-1, Math.min(1, data[i]))
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([buf], { type: 'audio/wav' })
}
