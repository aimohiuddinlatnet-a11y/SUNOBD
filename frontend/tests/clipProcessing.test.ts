// STU-005 reverse, STU-004 warp markers, STU-006 audio quantize: measured on click fixtures (offline PCM).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { addMarker, nudgeMarker, onsetSeconds, processPcm, quantizeMarkers, reversePatch, reversePcm } from '../src/audio/clipProcessing.ts'
import { clipBuffer, markersKey, needsProcessing, processedKey, warpKey } from '../src/audio/timelineTypes.ts'
import type { Clip } from '../src/audio/timelineTypes.ts'

const SR = 44100
function clicksAt(times: number[], seconds: number): Float32Array {
  const x = new Float32Array(Math.round(SR * seconds))
  for (const t of times) x[Math.round(t * SR)] = 0.8
  return x
}
function clickTimes(y: Float32Array): number[] {
  const out: number[] = []
  for (let i = 0; i < y.length; i++) if (Math.abs(y[i]) > 0.08) { out.push(i / SR); i += Math.round(0.03 * SR) }
  return out
}

test('reversePcm mirrors every sample exactly; twice is the identity', () => {
  const x = new Float32Array(1000).map((_, i) => Math.sin(i * 0.1) * (i / 1000))
  const [r] = reversePcm([x])
  for (let i = 0; i < x.length; i++) assert.equal(r[i], x[x.length - 1 - i])
  assert.deepEqual(reversePcm([r])[0], x)
})

test('reverse via processPcm: clicks at 0.5, 1.0, 2.5 s of a 3 s clip land at 2.5, 2.0, 0.5 s (within 1 sample)', () => {
  const x = clicksAt([0.5, 1.0, 2.5], 3)
  const [y] = processPcm([x], SR, { reversed: true, dstSeconds: 3 })
  assert.equal(y.length, x.length)
  const t = clickTimes(y)
  assert.equal(t.length, 3)
  ;[0.5, 2.0, 2.5].forEach((want, i) => assert.ok(Math.abs(t[i] - want) <= 1 / SR + 1e-9, `${t[i]} vs ${want}`))
})

test('reversePatch mirrors trims, swaps fades and mirrors markers; applying it twice restores the clip', () => {
  const clip = { trimStart: 1, trimEnd: 2.5, fadeInDuration: 0.1, fadeOutDuration: 0.4, warpMarkers: [{ src: 1.5, dst: 1.6 }], reversed: false }
  const p = reversePatch(clip, 4, 4)
  assert.deepEqual([p.reversed, p.trimStart, p.trimEnd, p.fadeInDuration, p.fadeOutDuration], [true, 1.5, 3, 0.4, 0.1])
  assert.deepEqual(p.warpMarkers, [{ src: 2.5, dst: 2.4 }])
  const back = reversePatch({ ...clip, ...p }, 4, 4)
  assert.deepEqual([back.reversed, back.trimStart, back.trimEnd, back.fadeInDuration, back.fadeOutDuration], [false, 1, 2.5, 0.1, 0.4])
  assert.deepEqual(back.warpMarkers, [{ src: 1.5, dst: 1.6 }])
})

test('warp marker: the click under it moves to its dst, the clip keeps its length, clicks before/after are only squeezed', () => {
  const x = clicksAt([0, 0.5, 1.0, 1.5, 2.0, 2.5], 3)
  // the click at 1.0 s plays at 1.3 s instead: earlier material stretched, later squeezed
  const [y] = processPcm([x], SR, { markers: [{ src: 1.0, dst: 1.3 }], dstSeconds: 3 })
  assert.equal(y.length, 3 * SR)
  const t = clickTimes(y)
  const ideal = [0, 0.65, 1.3, 1.3 + 0.5 * (1.7 / 2), 1.3 + 1.0 * (1.7 / 2), 1.3 + 1.5 * (1.7 / 2)]
  assert.equal(t.length, 6, `clicks ${t.join(',')}`)
  ideal.forEach((w, i) => assert.ok(Math.abs(t[i] - w) < 0.002, `click ${i}: ${t[i]} vs ${w}`))
})

test('warp markers together with a tempo stretch (dst 4 s from a 3 s source)', () => {
  const x = clicksAt([0, 1.0, 2.0], 3)
  const [y] = processPcm([x], SR, { markers: [{ src: 1.0, dst: 1.0 }], dstSeconds: 4 })
  assert.equal(y.length, 4 * SR)
  const t = clickTimes(y)
  ;[0, 1.0, 1.0 + 3.0 / 2].forEach((w, i) => assert.ok(Math.abs(t[i] - w) < 0.002, `click ${i}: ${t[i]} vs ${w}`))
})

test('a marker inside a sustained tone does not click (no discontinuity larger than the tone itself)', () => {
  const n = SR * 2
  const x = new Float32Array(n).map((_, i) => 0.5 * Math.sin((2 * Math.PI * 220 * i) / SR))
  const [y] = processPcm([x], SR, { markers: [{ src: 1.0, dst: 0.8 }], dstSeconds: 2 })
  let maxStep = 0
  for (let i = 1; i < y.length; i++) maxStep = Math.max(maxStep, Math.abs(y[i] - y[i - 1]))
  // a 220 Hz sine at 0.5 has a max sample step of 0.5 x 2pi x 220 / 44100 = 0.0157
  assert.ok(maxStep < 0.06, `max step ${maxStep}`)
})

test('invalid markers (unsorted, outside, too close) are ignored', () => {
  const x = clicksAt([0.5], 1)
  const [y] = processPcm([x], SR, { markers: [{ src: 5, dst: 5 }, { src: -1, dst: 0.2 }, { src: 0.5, dst: 0.5 }], dstSeconds: 1 })
  assert.equal(y.length, SR)
  assert.ok(Math.abs(clickTimes(y)[0] - 0.5) < 0.002)
})

test('addMarker / nudgeMarker', () => {
  const m = addMarker(undefined, 1, 1)
  assert.deepEqual(m, [{ src: 1, dst: 1 }])
  assert.deepEqual(addMarker(m, 1.004, 1), m)
  const m2 = addMarker(m, 2, 2)
  assert.deepEqual(m2.map((k) => k.dst), [1, 3])
  const moved = nudgeMarker(m2, 1.02, 0.05)
  assert.ok(moved && Math.abs(moved[0].dst - 1.05) < 1e-12 && moved[1].dst === 3)
  assert.equal(nudgeMarker(m2, 10, 0.1), null)
})

test('audio quantize: clicks 20-50 ms off a 1/4 s grid land within 1 ms of it (strength 1) and halfway at strength 0.5', () => {
  const src = [0.27, 0.53, 0.97, 1.26, 1.69]
  const x = clicksAt(src, 2.2)
  const onsets = onsetSeconds([x], SR)
  assert.equal(onsets.length, 5)
  const grid = 0.25
  const markers = quantizeMarkers({ onsetsSrc: onsets, sf: 1, timelineStart: 0, trimStart: 0, gridSec: grid, srcLen: 2.2 })
  const [y] = processPcm([x], SR, { markers, dstSeconds: 2.2 })
  const t = clickTimes(y)
  assert.equal(t.length, 5)
  const before = src.map((s) => Math.abs(s - Math.round(s / grid) * grid))
  const after = t.map((s) => Math.abs(s - Math.round(s / grid) * grid))
  assert.ok(Math.max(...before) > 0.02, 'fixture is off the grid')
  assert.ok(Math.max(...after) < 0.001, `after: ${after.join(',')}`)
  const half = quantizeMarkers({ onsetsSrc: onsets, sf: 1, timelineStart: 0, trimStart: 0, gridSec: grid, strength: 0.5, srcLen: 2.2 })
  const [h] = processPcm([x], SR, { markers: half, dstSeconds: 2.2 })
  const th = clickTimes(h)
  th.forEach((s, i) => assert.ok(Math.abs(s - (src[i] + (Math.round(src[i] / grid) * grid - src[i]) / 2)) < 0.002))
})

test('quantize accounts for the clip position and trim (grid is the timeline\'s)', () => {
  // clip starts at 0.1 s on the timeline: onset at source 0.40 sits at 0.50 (on the grid, stays); source 0.55 at 0.65 -> 0.75
  const m = quantizeMarkers({ onsetsSrc: [0.4, 0.55], sf: 1, timelineStart: 0.1, trimStart: 0, gridSec: 0.25, srcLen: 2 })
  assert.deepEqual(m.map((k) => [k.src, Math.round(k.dst * 1e6) / 1e6]), [[0.4, 0.4], [0.55, 0.65]])
  // a trimmed clip: trimStart 0.2 moves where the onset is on the timeline (0.1 + (0.55 - 0.2) = 0.45 -> 0.5)
  const t = quantizeMarkers({ onsetsSrc: [0.55], sf: 1, timelineStart: 0.1, trimStart: 0.2, gridSec: 0.25, srcLen: 2 })
  assert.equal(Math.round(t[0].dst * 1e6) / 1e6, 0.6)
})

test('buffer keys: plain warp keeps warpKey; reversed/markers get their own key; clipBuffer falls back to the source until built', () => {
  const base: Clip = { id: 'a', type: 'audio', sourceUrl: '/s.wav', sourceLabel: 's', timelineStart: 0, trimStart: 0, trimEnd: 3 }
  assert.equal(processedKey(base, 120), null)
  assert.equal(processedKey({ ...base, warpEnabled: true, originalBpm: 100 }, 120), warpKey({ ...base, originalBpm: 100 }, 120))
  const rev = { ...base, reversed: true }
  assert.ok(needsProcessing(rev) && !needsProcessing(base))
  const k1 = processedKey(rev, 120)!
  assert.notEqual(k1, processedKey({ ...rev, warpMarkers: [{ src: 1, dst: 1.1 }] }, 120))
  assert.notEqual(markersKey([{ src: 1, dst: 1.1 }]), markersKey([{ src: 1, dst: 1.2 }]))
  const buffers = new Map<string, AudioBuffer>()
  const srcBuf = { duration: 3 } as AudioBuffer
  buffers.set('/s.wav', srcBuf)
  assert.equal(clipBuffer(rev, 120, buffers)?.buffer, srcBuf)
  const procBuf = { duration: 3 } as AudioBuffer
  buffers.set(k1, procBuf)
  assert.equal(clipBuffer(rev, 120, buffers)?.buffer, procBuf)
  assert.equal(clipBuffer(base, 120, buffers)?.buffer, srcBuf)
})
