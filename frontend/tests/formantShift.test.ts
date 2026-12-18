// DAW-010 / STU-007: semitone pitch shift keeps the duration, and the formant shift moves the vocal-tract resonances
// without moving the pitch. Measured on a synthetic vowel (impulse train through two resonators): F0 by
// autocorrelation, F1/F2 by the peaks of the harmonic-smoothed long-term spectrum.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fft, formantWarp, shiftPcm } from '../src/audio/formantShift.ts'

const SR = 44100
function vowel(f0: number, seconds: number, f1 = 600, f2 = 1800): Float32Array {
  const n = Math.round(SR * seconds)
  const x = new Float32Array(n)
  const per = SR / f0
  for (let k = 0; k * per < n; k++) x[Math.round(k * per)] = 1
  const res = (src: Float32Array, f: number, bw: number): Float32Array => {
    const r = Math.exp(-Math.PI * bw / SR), a1 = -2 * r * Math.cos(2 * Math.PI * f / SR), a2 = r * r
    const y = new Float32Array(src.length)
    for (let i = 0; i < src.length; i++) y[i] = src[i] - a1 * (y[i - 1] ?? 0) - a2 * (y[i - 2] ?? 0)
    return y
  }
  const a = res(x, f1, 80), b = res(x, f2, 120)
  const out = new Float32Array(n)
  let m = 0
  for (let i = 0; i < n; i++) { out[i] = a[i] + b[i]; m = Math.max(m, Math.abs(out[i])) }
  for (let i = 0; i < n; i++) out[i] /= m
  return out
}
function f0Of(x: Float32Array): number {
  const seg = x.subarray(Math.round(SR * 0.3), Math.round(SR * 1.1))
  let best = 0, bl = 0
  for (let lag = Math.round(SR / 500); lag < Math.round(SR / 70); lag++) {
    let s = 0
    for (let i = 0; i + lag < seg.length; i++) s += seg[i] * seg[i + lag]
    if (s > best) { best = s; bl = lag }
  }
  return SR / bl
}
/** Long-term magnitude spectrum, smoothed over ~400 Hz so the harmonics melt into the envelope. */
function envPeak(x: Float32Array, lo: number, hi: number): number {
  const N = 4096, acc = new Float64Array(N / 2)
  for (let s = Math.round(SR * 0.3); s + N < Math.min(x.length, SR * 1.4); s += 1024) {
    const re = new Float64Array(N), im = new Float64Array(N)
    for (let i = 0; i < N; i++) re[i] = x[s + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N))
    fft(re, im)
    for (let k = 0; k < N / 2; k++) acc[k] += Math.hypot(re[k], im[k])
  }
  const w = Math.round(200 / (SR / N))
  let bestK = 0, bv = -1
  for (let k = Math.round(lo / (SR / N)); k < Math.round(hi / (SR / N)); k++) {
    let s = 0
    for (let j = -w; j <= w; j++) s += acc[k + j]
    if (s > bv) { bv = s; bestK = k }
  }
  return bestK * (SR / N)
}

const x = vowel(140, 1.6)
test('measurement baseline: F0 140 Hz, F1 ~600, F2 ~1800', () => {
  assert.ok(Math.abs(f0Of(x) - 140) < 3)
  assert.ok(Math.abs(envPeak(x, 300, 1100) - 600) < 120, String(envPeak(x, 300, 1100)))
  assert.ok(Math.abs(envPeak(x, 1300, 2800) - 1800) < 200)
})
test('formant +4 st: formants move up ~26 %, F0 unchanged, length unchanged', () => {
  const y = formantWarp(x, SR, Math.pow(2, 4 / 12))
  assert.equal(y.length, x.length)
  assert.ok(Math.abs(f0Of(y) - f0Of(x)) < 3, `f0 ${f0Of(y)}`)
  const f1 = envPeak(y, 300, 1400), f2 = envPeak(x, 1300, 2800), f2y = envPeak(y, 1300, 2800)
  assert.ok(f1 > 600 * 1.12, `F1 ${f1}`)
  assert.ok(f2y > f2 * 1.1, `F2 ${f2y} vs ${f2}`)
})
test('formant -4 st: formants move down, F0 unchanged', () => {
  const y = formantWarp(x, SR, Math.pow(2, -4 / 12))
  assert.ok(Math.abs(f0Of(y) - f0Of(x)) < 3)
  assert.ok(envPeak(y, 300, 1100) < 600 * 0.9, String(envPeak(y, 300, 1100)))
})
test('pitch +3 st keeps duration, moves F0 by 3 st and (default) keeps the formants', () => {
  const y = shiftPcm([x], SR, 3)[0]
  assert.equal(y.length, x.length)
  assert.ok(Math.abs(f0Of(y) / f0Of(x) - Math.pow(2, 3 / 12)) < 0.03, `ratio ${f0Of(y) / f0Of(x)}`)
  assert.ok(Math.abs(envPeak(y, 300, 1100) - envPeak(x, 300, 1100)) < 130, String(envPeak(y, 300, 1100)))
})
test('pitch 0, formant 0 is the identity', () => {
  const y = shiftPcm([x], SR, 0, 0)[0]
  assert.equal(y.length, x.length)
  assert.equal(y[1000], x[1000])
})
