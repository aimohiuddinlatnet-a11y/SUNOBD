// Pure helpers for the Score Studio preview: waveform envelope, level inside/outside dialogue regions, drift statistics.
// No DOM here so the numbers can be unit-tested.

/** Peak envelope in `bins` equal slices (0..1). */
export function envelope(samples: Float32Array, bins: number): number[] {
  const out: number[] = new Array(Math.max(1, bins)).fill(0)
  if (!samples.length) return out
  const per = samples.length / out.length
  for (let b = 0; b < out.length; b++) {
    const s = Math.floor(b * per), e = Math.min(samples.length, Math.max(s + 1, Math.floor((b + 1) * per)))
    let m = 0
    for (let i = s; i < e; i++) { const a = Math.abs(samples[i]); if (a > m) m = a }
    out[b] = m
  }
  return out
}

/** RMS in dBFS of the samples inside [startUs,endUs) (null when the range is empty). */
export function rmsDb(samples: Float32Array, sampleRate: number, startUs: number, endUs: number): number | null {
  const s = Math.max(0, Math.floor((startUs / 1e6) * sampleRate)), e = Math.min(samples.length, Math.floor((endUs / 1e6) * sampleRate))
  if (e <= s) return null
  let acc = 0
  for (let i = s; i < e; i++) acc += samples[i] * samples[i]
  const rms = Math.sqrt(acc / (e - s))
  return rms > 0 ? 20 * Math.log10(rms) : -120
}

export interface Region { start_us: number; end_us: number }

/** Mean level (dB, from the mean power) inside the regions and in the rest of the clip; the difference is the audible ducking. */
export function duckingLevels(samples: Float32Array, sampleRate: number, regions: Region[]): { insideDb: number | null; outsideDb: number | null; depthDb: number | null } {
  const total = samples.length
  const mask = new Uint8Array(total)
  for (const r of regions) {
    const s = Math.max(0, Math.floor((r.start_us / 1e6) * sampleRate)), e = Math.min(total, Math.floor((r.end_us / 1e6) * sampleRate))
    for (let i = s; i < e; i++) mask[i] = 1
  }
  let pi = 0, ni = 0, po = 0, no = 0
  for (let i = 0; i < total; i++) { const p = samples[i] * samples[i]; if (mask[i]) { pi += p; ni++ } else { po += p; no++ } }
  const db = (p: number, n: number) => (n ? (p > 0 ? 10 * Math.log10(p / n) : -120) : null)
  const insideDb = db(pi, ni), outsideDb = db(po, no)
  return { insideDb, outsideDb, depthDb: insideDb !== null && outsideDb !== null ? outsideDb - insideDb : null }
}

/** Running drift statistics between the video clock and the audio clock, in milliseconds. */
export function driftStats(samplesMs: number[]): { n: number; maxAbsMs: number; meanAbsMs: number; p95AbsMs: number } {
  const a = samplesMs.map(Math.abs).sort((x, y) => x - y)
  if (!a.length) return { n: 0, maxAbsMs: 0, meanAbsMs: 0, p95AbsMs: 0 }
  return { n: a.length, maxAbsMs: a[a.length - 1], meanAbsMs: a.reduce((s, v) => s + v, 0) / a.length, p95AbsMs: a[Math.min(a.length - 1, Math.floor(0.95 * a.length))] }
}
