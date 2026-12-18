// Batch U edit2: STU-006 first-hit quantize at t=0, STU-002 overview peaks (exact against a brute-force scan), STU-009 audio loop clip.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { normalizeMarkers, processPcm, quantizeMarkers } from '../src/audio/clipProcessing.ts'
import { enforceRatios, markersValid } from '../src/audio/warpMarkers.ts'
import { overviewPeaks, overviewSeekTime } from '../src/audio/overviewPeaks.ts'

const SR = 44100
const clicksAt = (times: number[], seconds: number): Float32Array => {
  const x = new Float32Array(Math.round(SR * seconds))
  for (const t of times) x[Math.round(t * SR)] = 0.8
  return x
}
const clickTimes = (y: Float32Array): number[] => {
  const out: number[] = []
  for (let i = 0; i < y.length; i++) if (Math.abs(y[i]) > 0.08) { out.push(i / SR); i += Math.round(0.03 * SR) }
  return out
}

test('STU-006: a first hit whose grid line is the clip start gets a marker at dst 0, and the render puts it on the start', () => {
  const hits = [0.1, 0.62, 1.05, 1.58]
  const m = quantizeMarkers({ onsetsSrc: hits, sf: 1, timelineStart: 0, trimStart: 0, gridSec: 0.25, srcLen: 2 })
  assert.deepEqual(m[0], { src: 0.1, dst: 0 })
  assert.equal(m.length, 4)
  const [y] = processPcm([clicksAt(hits, 2)], SR, { markers: m, dstSeconds: 2 })
  const out = clickTimes(y)
  assert.equal(out.length, 4)
  assert.ok(Math.abs(out[0] - 0) < 0.002, `first hit at ${out[0]}`)
  assert.ok(Math.abs(out[1] - 0.5) < 0.002)
  assert.ok(Math.abs(out[2] - 1.0) < 0.002)
  assert.ok(Math.abs(out[3] - 1.5) < 0.002)
})
test('STU-006: only a first marker may sit at dst 0, and only for a short lead-in (<= 0.5 s)', () => {
  assert.equal(normalizeMarkers([{ src: 0.1, dst: 0 }, { src: 1, dst: 0 }], 2, 2).length, 1)
  assert.equal(normalizeMarkers([{ src: 0.9, dst: 0 }], 2, 2).length, 0)
  assert.equal(enforceRatios([{ src: 0.1, dst: 0 }, { src: 1, dst: 1 }], 2, 2).length, 2)
  assert.equal(markersValid([{ src: 0.1, dst: 0 }, { src: 1, dst: 1 }], 2, 2), true)
  assert.equal(markersValid([{ src: 0.9, dst: 0 }], 2, 2), false)
  // negative targets (a grid line before the clip) clamp to the start
  const m = quantizeMarkers({ onsetsSrc: [0.1], sf: 1, timelineStart: 0.2, trimStart: 0, gridSec: 1, srcLen: 2 })
  assert.deepEqual(m, [{ src: 0.1, dst: 0 }])
})

function fakeBuffer(data: Float32Array[], sr = SR): AudioBuffer {
  return { sampleRate: sr, length: data[0].length, numberOfChannels: data.length, duration: data[0].length / sr, getChannelData: (c: number) => data[c] } as unknown as AudioBuffer
}
function brute(data: Float32Array[], sr: number, t0: number, t1: number): [number, number] {
  let lo = 0, hi = 0
  for (const d of data) for (let i = Math.floor(t0 * sr); i < Math.min(d.length, Math.ceil(t1 * sr)); i++) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]) }
  return [lo, hi]
}
test('STU-002: overview peaks equal a brute-force min/max of the samples under each column (stereo, odd bin edges)', () => {
  const n = SR * 3 + 17
  const l = new Float32Array(n).map((_, i) => Math.sin(i * 0.013) * (0.2 + 0.6 * ((i * 7919) % 1000) / 1000))
  const r = new Float32Array(n).map((_, i) => ((i * 104729) % 977) / 977 - 0.5)
  const buf = fakeBuffer([l, r])
  const bins = 301
  const dur = buf.duration
  const pk = overviewPeaks([{ start: 0, dur, buffer: buf, bufferStretch: 1, trimStart: 0 }], dur, bins)
  for (let i = 0; i < bins; i++) {
    const [lo, hi] = brute([l, r], SR, (i * dur) / bins, ((i + 1) * dur) / bins)
    assert.equal(pk.min[i], lo, `min ${i}`)
    assert.equal(pk.max[i], hi, `max ${i}`)
  }
})
test('STU-002: a clip placed later and trimmed shows only its own window; empty columns stay 0', () => {
  const x = new Float32Array(SR * 2).fill(0.5)
  const buf = fakeBuffer([x])
  const pk = overviewPeaks([{ start: 4, dur: 1, buffer: buf, bufferStretch: 1, trimStart: 0.5 }], 10, 100)
  for (let i = 0; i < 100; i++) assert.equal(pk.max[i], i >= 40 && i < 50 ? 0.5 : 0, `bin ${i}`)
})
test('STU-002: a looping clip repeats its loop range across a window longer than the source', () => {
  // source 1 s: first half 0.2, second half 0.9; loop range = the second half (0.5..1 s)
  const x = new Float32Array(SR); x.fill(0.2, 0, SR / 2); x.fill(0.9, SR / 2)
  const buf = fakeBuffer([x])
  const pk = overviewPeaks([{ start: 0, dur: 4, buffer: buf, bufferStretch: 1, trimStart: 0, loopRange: { start: 0.5, end: 1 } }], 4, 40)
  assert.equal(pk.max[0], Math.fround(0.2)) // 0..0.1 s: the intro
  for (let i = 6; i < 40; i++) assert.equal(pk.max[i], Math.fround(0.9), `bin ${i}`) // after 0.6 s only the loop plays
})
test('STU-002: seek time from a fraction of the strip', () => {
  assert.equal(overviewSeekTime(0.5, 30), 15)
  assert.equal(overviewSeekTime(-1, 30), 0)
  assert.equal(overviewSeekTime(2, 30), 30)
})

