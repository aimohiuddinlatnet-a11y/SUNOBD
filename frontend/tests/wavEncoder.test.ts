// WAV export quality (WP09 C): TPDF-dithered 16-bit and true 24-bit. The noise floor of dithered vs truncated 16-bit is
// measured on synthetic signals (no audio device): error RMS in LSB, a sine below 1 LSB, and the spurious-free range of a
// small sine. The legacy encoder (truncation toward zero, as DataView.setInt16 did) is reproduced here as the reference.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { encodeWavBytes, makeRng } from '../src/audio/wavEncoder.ts'

const SR = 48000
const N = 1 << 16

function decode(bytes: Uint8Array): { bits: number; ch: number; sr: number; data: Float64Array[]; raw: Int32Array[] } {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const tag = (o: number) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3))
  assert.equal(tag(0), 'RIFF'); assert.equal(tag(8), 'WAVE'); assert.equal(tag(12), 'fmt '); assert.equal(tag(36), 'data')
  const ch = v.getUint16(22, true), sr = v.getUint32(24, true), bits = v.getUint16(34, true)
  assert.equal(v.getUint16(20, true), 1)
  assert.equal(v.getUint16(32, true), ch * bits / 8)
  assert.equal(v.getUint32(28, true), sr * ch * bits / 8)
  const dataSize = v.getUint32(40, true)
  assert.equal(v.getUint32(4, true), 36 + dataSize)
  assert.equal(bytes.byteLength, 44 + dataSize)
  const frames = dataSize / (ch * bits / 8)
  const full = bits === 24 ? 8388608 : 32768
  const data = Array.from({ length: ch }, () => new Float64Array(frames))
  const raw = Array.from({ length: ch }, () => new Int32Array(frames))
  let o = 44
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < ch; c++) {
      let s: number
      if (bits === 16) { s = v.getInt16(o, true); o += 2 } else {
        s = v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getUint8(o + 2) << 16)
        if (s & 0x800000) s -= 0x1000000
        o += 3
      }
      raw[c][i] = s
      data[c][i] = s / full
    }
  }
  return { bits, ch, sr, data, raw }
}

/** The previous encoder: scale by 32767/32768 and let setInt16 truncate toward zero. */
function truncated16(x: Float32Array): Float64Array {
  const out = new Float64Array(x.length)
  for (let i = 0; i < x.length; i++) {
    const s = Math.max(-1, Math.min(1, x[i]))
    out[i] = Math.trunc(s < 0 ? s * 0x8000 : s * 0x7fff)
  }
  return out
}

function sine(amplitudeLsb: number, cycles: number, n = N): Float32Array {
  const a = new Float32Array(n)
  for (let i = 0; i < n; i++) a[i] = (amplitudeLsb / 32768) * Math.sin((2 * Math.PI * cycles * i) / n)
  return a
}

/** Magnitude spectrum (bins 0..n/2) of a real signal, radix-2 FFT. */
function spectrum(x: ArrayLike<number>): Float64Array {
  const n = x.length
  const re = Float64Array.from(x as ArrayLike<number> as number[]), im = new Float64Array(n)
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]] }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k)
        const a = i + k, b = i + k + len / 2
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti
      }
    }
  }
  const mag = new Float64Array(n / 2 + 1)
  for (let k = 0; k <= n / 2; k++) mag[k] = Math.hypot(re[k], im[k]) / (n / 2)
  return mag
}

/** Fundamental over the strongest other bin, in dB (DC excluded). */
function sfdrDb(sig: ArrayLike<number>, bin: number): number {
  const m = spectrum(sig)
  let spur = 0
  for (let k = 1; k < m.length; k++) if (Math.abs(k - bin) > 1) spur = Math.max(spur, m[k])
  return 20 * Math.log10(m[bin] / spur)
}

const rms = (a: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s / a.length) }

test('header and sizes: 16-bit and 24-bit, stereo', () => {
  const l = sine(1000, 50, 1000), r = sine(500, 70, 1000)
  const b16 = decode(encodeWavBytes([l, r], 44100, { seed: 1 }))
  assert.deepEqual([b16.bits, b16.ch, b16.sr, b16.data[0].length], [16, 2, 44100, 1000])
  const b24 = decode(encodeWavBytes([l, r], 44100, { bitDepth: 24 }))
  assert.deepEqual([b24.bits, b24.ch, b24.sr, b24.data[0].length], [24, 2, 44100, 1000])
})

test('the dither is deterministic for a seed, different for another, and absent with dither none', () => {
  const x = sine(300, 37, 4096)
  const a = encodeWavBytes([x], SR, { seed: 7 }), b = encodeWavBytes([x], SR, { seed: 7 }), c = encodeWavBytes([x], SR, { seed: 8 })
  assert.deepEqual(a, b)
  assert.notDeepEqual(a, c)
  const n1 = encodeWavBytes([x], SR, { dither: 'none' }), n2 = encodeWavBytes([x], SR, { dither: 'none', seed: 99 })
  assert.deepEqual(n1, n2) // rounding to nearest only: no random input at all
  const r = makeRng(5); const v = Array.from({ length: 10000 }, () => r())
  assert.ok(v.every((u) => u >= 0 && u < 1)); assert.ok(Math.abs(v.reduce((s, u) => s + u, 0) / v.length - 0.5) < 0.01)
})

test('noise floor: TPDF dither is signal-independent with 0.5 LSB RMS, below the truncated encoder (0.58 LSB) and unbiased', () => {
  const rng = makeRng(123)
  const x = new Float32Array(N)
  for (let i = 0; i < N; i++) x[i] = (rng() * 2 - 1) * 0.5 // a busy full-range-ish signal: errors are uniform
  const ideal = Float64Array.from(x, (v) => v * 32768)
  const dith = decode(encodeWavBytes([x], SR, { seed: 42 })).raw[0]
  const rnd = decode(encodeWavBytes([x], SR, { dither: 'none' })).raw[0]
  const trunc = truncated16(x)
  const err = (q: ArrayLike<number>) => Float64Array.from(ideal, (v, i) => q[i] - v)
  const eD = err(dith), eR = err(rnd), eT = err(trunc)
  const dc = (e: Float64Array) => e.reduce((s, v) => s + v, 0) / e.length
  console.log(`noise floor (LSB rms): dithered ${rms(eD).toFixed(4)} (theory 0.5), rounded ${rms(eR).toFixed(4)} (0.2887), truncated ${rms(eT).toFixed(4)} (0.5774 + the old 32767 scale error); dc ${dc(eD).toFixed(4)} / ${dc(eT).toFixed(4)}`)
  assert.ok(Math.abs(rms(eD) - 0.5) < 0.02, 'dithered rms')
  assert.ok(Math.abs(rms(eR) - Math.sqrt(1 / 12)) < 0.01, 'rounded rms')
  assert.ok(rms(eT) > rms(eD) + 0.05, 'truncation is noisier than dither')
  assert.ok(Math.abs(dc(eD)) < 0.02, 'dither has no DC bias')
  // quantisation to whole LSB steps
  assert.ok(dith.every((v) => Number.isInteger(v)))
})

test('a sine below 1 LSB survives dither and vanishes when truncated', () => {
  const cycles = 1013
  const x = sine(0.5, cycles)
  const dith = decode(encodeWavBytes([x], SR, { seed: 9 })).raw[0]
  const trunc = truncated16(x)
  const fd = spectrum(dith)[cycles], ft = spectrum(trunc)[cycles]
  console.log(`0.5 LSB sine, fundamental: dithered ${fd.toFixed(3)} LSB (true 0.500), truncated ${ft.toFixed(3)} LSB`)
  assert.ok(Math.abs(fd - 0.5) < 0.05, 'the dithered file still holds the tone at its level')
  assert.equal(ft, 0, 'truncation deletes it')
})

test('spurious-free range of a 3 LSB sine: dither leaves no harmonic spurs, truncation does', () => {
  const cycles = 1013
  const x = sine(3, cycles)
  const dith = decode(encodeWavBytes([x], SR, { seed: 11 })).raw[0]
  const trunc = truncated16(x)
  const sd = sfdrDb(dith, cycles), st = sfdrDb(trunc, cycles)
  console.log(`3 LSB sine SFDR: dithered ${sd.toFixed(1)} dB, truncated ${st.toFixed(1)} dB`)
  assert.ok(sd > st + 6, `dithered ${sd} should beat truncated ${st} by 6 dB or more`)
})

test('24-bit: round-trip error is at most half a 24-bit LSB and the file really holds 24 bits', () => {
  const rng = makeRng(77)
  const x = new Float32Array(20000)
  for (let i = 0; i < x.length; i++) x[i] = (rng() * 2 - 1) * 0.9
  const d = decode(encodeWavBytes([x, x], SR, { bitDepth: 24 }))
  let maxErr = 0
  for (let i = 0; i < x.length; i++) maxErr = Math.max(maxErr, Math.abs(d.raw[0][i] - x[i] * 8388608))
  assert.ok(maxErr <= 0.5 + 1e-9, `max error ${maxErr} LSB24`)
  assert.ok(new Set(d.raw[0].map((v) => v & 0xff)).size > 200, 'the low byte carries signal (not a 16-bit file padded)')
  // 24-bit floors are 48 dB below 16-bit: error rms vs dithered 16
  const e16 = decode(encodeWavBytes([x], SR, { seed: 1 })).data[0]
  const e24 = d.data[0]
  const r16 = rms(Float64Array.from(e16, (v, i) => v - x[i])), r24 = rms(Float64Array.from(e24, (v, i) => v - x[i]))
  console.log(`rms error vs source: 16-bit dithered ${(20 * Math.log10(r16)).toFixed(1)} dBFS, 24-bit ${(20 * Math.log10(r24)).toFixed(1)} dBFS`)
  assert.ok(r24 < r16 / 200)
})

test('full scale and clipping: +-1 and beyond stay in range, 24-bit too', () => {
  const x = Float32Array.from([1, -1, 1.5, -1.5, 0, 0.9999999])
  const a = decode(encodeWavBytes([x], SR, { dither: 'none' })).raw[0]
  assert.deepEqual(Array.from(a.slice(0, 5)), [32767, -32768, 32767, -32768, 0])
  const b = decode(encodeWavBytes([x], SR, { bitDepth: 24 })).raw[0]
  assert.deepEqual(Array.from(b.slice(0, 5)), [8388607, -8388608, 8388607, -8388608, 0])
  const d = decode(encodeWavBytes([x], SR, { seed: 3 })).raw[0] // dithered: still clamped
  assert.ok(Array.from(d).every((v) => v >= -32768 && v <= 32767))
})
