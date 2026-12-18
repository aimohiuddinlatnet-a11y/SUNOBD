/**
 * Whole-project waveform overview (STU-002): min/max peaks per column of the timeline, computed from the decoded
 * clip buffers (never from a picture of them). Per column the envelope is the union of the audio clips under it
 * (lowest min, highest max), so a single clip's strip is exactly that clip's own peaks; it is a map of where sound
 * is, not a mix.
 */
import { bufferPeaks, PEAK_BLOCK } from './waveformPeaks.ts'

export interface OverviewClip {
  /** Timeline second the clip's window starts at, and its length in timeline seconds. */
  start: number
  dur: number
  buffer: AudioBuffer
  /** Buffer seconds per source second (the stretch the buffer carries) and the window's first source second. */
  bufferStretch: number
  trimStart: number
  /** A looping clip repeats [start, end) of its buffer (buffer seconds) across the window. */
  loopRange?: { start: number; end: number }
  /** The clip's reverse etc. are already in the buffer; muted clips are left out by the caller. */
}

export interface OverviewPeaks { min: Float32Array; max: Float32Array; bins: number; duration: number }

export function overviewPeaks(clips: readonly OverviewClip[], duration: number, bins: number): OverviewPeaks {
  const n = Math.max(1, Math.floor(bins))
  const min = new Float32Array(n)
  const max = new Float32Array(n)
  if (!(duration > 0)) return { min, max, bins: n, duration: 0 }
  const binSec = duration / n
  for (const c of clips) {
    if (!(c.dur > 0)) continue
    const { min: bmin, max: bmax } = bufferPeaks(c.buffer)
    const chans = Array.from({ length: c.buffer.numberOfChannels }, (_, k) => c.buffer.getChannelData(k))
    const lr = c.loopRange && c.loopRange.end - c.loopRange.start > 0.001 ? c.loopRange : null
    const wrap = (sec: number): number => (lr && sec >= lr.end ? lr.start + ((sec - lr.start) % (lr.end - lr.start)) : sec)
    const i0 = Math.max(0, Math.floor(c.start / binSec))
    const i1 = Math.min(n - 1, Math.ceil((c.start + c.dur) / binSec) - 1)
    for (let i = i0; i <= i1; i++) {
      const t0 = Math.max(c.start, i * binSec)
      const t1 = Math.min(c.start + c.dur, (i + 1) * binSec)
      if (t1 <= t0) continue
      // buffer seconds of the column's two ends, as sample positions
      const sr = c.buffer.sampleRate
      const p0 = wrap(c.trimStart * c.bufferStretch + (t0 - c.start))
      const p1 = wrap(c.trimStart * c.bufferStretch + (t1 - c.start))
      let lo = min[i]
      let hi = max[i]
      // whole 64-sample blocks come from the cached peaks, the partial blocks at the two ends from the samples themselves,
      // so a column holds exactly the samples under it
      const scan = (sa: number, sb: number): void => {
        const a0 = Math.max(0, Math.floor(sa))
        const b0 = Math.min(c.buffer.length, Math.max(a0 + 1, Math.ceil(sb)))
        const blkA = Math.ceil(a0 / PEAK_BLOCK)
        const blkB = Math.floor(b0 / PEAK_BLOCK)
        const raw = (x0: number, x1: number): void => {
          for (const d of chans) for (let k = x0; k < x1; k++) { const v = d[k]; if (v < lo) lo = v; else if (v > hi) hi = v }
        }
        if (blkB <= blkA) { raw(a0, b0); return }
        raw(a0, blkA * PEAK_BLOCK)
        for (let k = blkA; k < blkB && k < bmin.length; k++) { if (bmin[k] < lo) lo = bmin[k]; if (bmax[k] > hi) hi = bmax[k] }
        raw(blkB * PEAK_BLOCK, b0)
      }
      // a column that crosses the loop seam covers the loop's tail and head
      if (lr && p1 < p0) { scan(p0 * sr, lr.end * sr); scan(lr.start * sr, p1 * sr) } else scan(p0 * sr, p1 * sr)
      min[i] = lo
      max[i] = hi
    }
  }
  return { min, max, bins: n, duration }
}

/** The timeline second under a pointer at fraction `f` (0..1) of the strip. */
export const overviewSeekTime = (f: number, duration: number): number => Math.max(0, Math.min(1, f)) * Math.max(0, duration)
