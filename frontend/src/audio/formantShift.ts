/**
 * Pitch shift and independent formant shift of PCM (DAW-010, STU-007; pure, no Web Audio).
 *
 * Formant shift: a short-time Fourier transform (Hann, 2048 frame, 512 hop). For each frame the spectral envelope is the
 * low-quefrency part of the log-magnitude cepstrum (cepstral smoothing). The envelope is warped along the frequency axis
 * by `ratio` (E'(f) = E(f / ratio)); the frame's magnitudes are multiplied by exp(E' - E) and its own phases are kept, so
 * the harmonic positions (the pitch) and the timing do not move while the vocal-tract resonances do.
 *
 * Pitch shift (duration unchanged): resample by 2^(st/12) (moves pitch and formants together), WSOLA-stretch back to the
 * original length (wsolaStretch.stretchPcm), then undo the formant movement with the same envelope warp, so by default a
 * pitch shift keeps the original timbre. `formantSemitones` then moves the formants by an extra amount, on its own too.
 */
import { stretchPcm } from './wsolaStretch.ts'

const FRAME = 2048
const HOP = 512

/** In-place radix-2 complex FFT (`inverse` also divides by n). */
export function fft(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) { const tr = re[i]; re[i] = re[j]; re[j] = tr; const ti = im[i]; im[i] = im[j]; im[j] = ti }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI / len) * (inverse ? 1 : -1)
    const wr = Math.cos(ang), wi = Math.sin(ang)
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr
        re[b] = re[a] - xr; im[b] = im[a] - xi
        re[a] += xr; im[a] += xi
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n }
}

/** Cubic-Hermite resampling by `ratio` (> 1 reads faster: shorter and higher). Length round(n / ratio). */
export function resamplePcm(x: Float32Array, ratio: number): Float32Array {
  const n = x.length
  const m = Math.max(1, Math.round(n / ratio))
  const out = new Float32Array(m)
  for (let i = 0; i < m; i++) {
    const pos = i * ratio
    const i1 = Math.floor(pos), f = pos - i1
    const p0 = x[Math.max(0, i1 - 1)], p1 = x[Math.min(n - 1, i1)], p2 = x[Math.min(n - 1, i1 + 1)], p3 = x[Math.min(n - 1, i1 + 2)]
    out[i] = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))
  }
  return out
}

/**
 * Moves the formants of `x` by `ratio` (> 1 up) keeping pitch and duration. Same length as the input.
 * `sampleRate` sets how smooth the envelope is (about 700 Hz of detail).
 */
export function formantWarp(x: Float32Array, sampleRate: number, ratio: number): Float32Array {
  const n = x.length
  if (!(ratio > 0) || Math.abs(ratio - 1) < 1e-4 || n < FRAME) return x.slice()
  const half = FRAME / 2
  const lifter = Math.max(8, Math.round(sampleRate / 700))
  const win = new Float64Array(FRAME)
  for (let i = 0; i < FRAME; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FRAME)
  const pad = FRAME
  const total = n + 2 * pad
  const out = new Float64Array(total)
  const wsum = new Float64Array(total)
  const re = new Float64Array(FRAME), im = new Float64Array(FRAME)
  const cr = new Float64Array(FRAME), ci = new Float64Array(FRAME)
  const logm = new Float64Array(half + 1), env = new Float64Array(half + 1)
  for (let start = -pad + HOP; start < n + pad - FRAME; start += HOP) {
    let energy = 0
    for (let i = 0; i < FRAME; i++) {
      const p = start + i
      const v = p >= 0 && p < n ? x[p] : 0
      re[i] = v * win[i]; im[i] = 0
      energy += re[i] * re[i]
    }
    if (energy < 1e-12) { // silence: nothing to warp, but the window sum must still grow
      for (let i = 0; i < FRAME; i++) wsum[start + pad + i] += win[i] * win[i]
      continue
    }
    fft(re, im)
    // log magnitude, symmetric, to the cepstrum
    for (let k = 0; k <= half; k++) logm[k] = Math.log(Math.hypot(re[k], im[k]) + 1e-9)
    for (let k = 0; k < FRAME; k++) { cr[k] = logm[k <= half ? k : FRAME - k]; ci[k] = 0 }
    fft(cr, ci, true)
    for (let q = 0; q < FRAME; q++) { const keep = q < lifter || q > FRAME - lifter; if (!keep) { cr[q] = 0 } ci[q] = 0 }
    fft(cr, ci)
    for (let k = 0; k <= half; k++) env[k] = cr[k]
    // warped envelope gain per bin, applied with the original phase (symmetric for the negative bins)
    for (let k = 0; k <= half; k++) {
      const src = k / ratio
      const k0 = Math.min(half, Math.floor(src)), k1 = Math.min(half, k0 + 1), f = src - k0
      const warped = src >= half ? env[half] : env[k0] * (1 - f) + env[k1] * f
      const g = Math.exp(Math.max(-3, Math.min(3, warped - env[k])))
      re[k] *= g; im[k] *= g
      if (k > 0 && k < half) { re[FRAME - k] *= g; im[FRAME - k] *= g }
    }
    fft(re, im, true)
    for (let i = 0; i < FRAME; i++) {
      out[start + pad + i] += re[i] * win[i]
      wsum[start + pad + i] += win[i] * win[i]
    }
  }
  const y = new Float32Array(n)
  for (let i = 0; i < n; i++) { const w = wsum[i + pad]; y[i] = w > 1e-3 ? out[i + pad] / w : x[i] }
  return y
}

/**
 * The semitone pitch shift of an audio clip's buffer, same duration. `formantSemitones` moves the formants on top of
 * the shift (0 keeps the original ones; pitch 0 + formant != 0 is a pure formant shift).
 */
export function shiftPcm(channels: Float32Array[], sampleRate: number, semitones: number, formantSemitones = 0): Float32Array[] {
  const p = Math.pow(2, semitones / 12)
  const fr = Math.pow(2, formantSemitones / 12)
  const keep = fr / p // envelope ratio to apply after the resample moved the formants by p
  const n = channels[0]?.length ?? 0
  let ch = channels
  if (Math.abs(p - 1) > 1e-6) {
    // resample moves pitch by p and shortens by p; the stretch restores the length (pitch unchanged by it)
    ch = stretchPcm(channels.map((c) => resamplePcm(c, p)), sampleRate, 1 / p, { noTransients: false })
    ch = ch.map((c) => (c.length === n ? c : fitLength(c, n)))
  }
  return Math.abs(keep - 1) < 1e-4 ? ch.map((c) => c.slice()) : ch.map((c) => formantWarp(c, sampleRate, keep))
}

function fitLength(c: Float32Array, n: number): Float32Array {
  const o = new Float32Array(n)
  o.set(c.subarray(0, Math.min(n, c.length)))
  return o
}
