// STU-004 warp markers: edit logic, ratio limits, grid snapping, warp-to-grid, tempo estimate, tempo rescale.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { dstBounds, enforceRatios, estimateBpmFromOnsets, followTempoPatch, MAX_SEGMENT_RATIO, MIN_SEGMENT_RATIO, markersValid, moveWarpMarker, nearestMarker, removeWarpMarker, rescaleMarkersForTempo, snapDst, warpSegments, warpToGrid } from '../src/audio/warpMarkers.ts'
import { processPcm } from '../src/audio/clipProcessing.ts'
import { singleTempoMap } from '../src/audio/tempoMap.ts'

test('moveWarpMarker clamps to neighbours and to the ratio limits', () => {
  const m = [{ src: 1, dst: 1 }, { src: 2, dst: 2 }]
  const far = moveWarpMarker(m, 0, 99, 4, 4)
  assert.ok(far[0].dst < m[1].dst)
  assert.ok(markersValid(far, 4, 4))
  const [lo, hi] = dstBounds(m, 0, 4, 4)
  assert.ok(lo >= 0.25 - 1e-9 && hi <= 2 - 0.25 * 1 + 1e-9)
  const back = moveWarpMarker(m, 0, -5, 4, 4)
  assert.ok(back[0].dst >= 0.25 - 1e-9 && markersValid(back, 4, 4))
  for (const s of warpSegments(far, 4, 4)) assert.ok(s.ratio >= MIN_SEGMENT_RATIO - 1e-9 && s.ratio <= MAX_SEGMENT_RATIO + 1e-9)
  assert.deepEqual(m, [{ src: 1, dst: 1 }, { src: 2, dst: 2 }]) // input not mutated
})

test('removeWarpMarker and nearestMarker', () => {
  const m = [{ src: 1, dst: 1.2 }, { src: 2, dst: 2.1 }]
  assert.deepEqual(removeWarpMarker(m, 0), [{ src: 2, dst: 2.1 }])
  assert.equal(nearestMarker(m, 1.9), 1)
  assert.equal(nearestMarker(m, 3.5), -1)
})

test('enforceRatios drops a marker that would over-stretch', () => {
  const kept = enforceRatios([{ src: 1, dst: 1 }, { src: 1.1, dst: 3 }, { src: 2, dst: 2.2 }], 4, 4)
  assert.deepEqual(kept.map((k) => k.src), [1, 2])
})

test('snapDst snaps to the tempo-map grid within the threshold, in the clip timeline', () => {
  const map = singleTempoMap(120) // beat = 0.5 s
  const clip = { timelineStart: 2, trimStart: 0 }
  assert.ok(Math.abs(snapDst(clip, 1, 0.52, map, 1, 0.05) - 0.5) < 1e-9) // timeline 2.52 -> 2.5 -> dst 0.5
  assert.equal(snapDst(clip, 1, 0.7, map, 1, 0.05), 0.7)
  // a trimmed clip: timeline 5 = dst 3 - trimStart(1)*sf(1)... grid at 5.0 -> dst 3.0 + trimStart
  const c2 = { timelineStart: 4, trimStart: 1 }
  assert.ok(Math.abs(snapDst(c2, 1, 1.98, map, 1, 0.05) - 2.0) < 1e-9)
})

test('warpToGrid maps onsets onto the grid, drops collisions and out-of-window onsets', () => {
  const map = singleTempoMap(120)
  const clip = { timelineStart: 0, trimStart: 0, trimEnd: 4 }
  const mk = warpToGrid({ onsetsSrc: [0.53, 1.02, 1.04, 1.47, 2.6, 9], clip, sf: 1, map, stepBeats: 1, srcLen: 4 })
  assert.deepEqual(mk.map((m) => +m.dst.toFixed(6)), [0.5, 1.0, 1.5, 2.5])
  assert.ok(markersValid(mk, 4, 4))
  const half = warpToGrid({ onsetsSrc: [0.6], clip, sf: 1, map, stepBeats: 1, strength: 0.5, srcLen: 4 })
  assert.ok(Math.abs(half[0].dst - 0.55) < 1e-9)
})

test('estimateBpmFromOnsets finds the tempo of an on-grid pattern', () => {
  const onsets = [0, 0.5, 1, 1.5, 2.25, 3, 3.5, 4].map((t) => t + 0.03)
  const r = estimateBpmFromOnsets(onsets)!
  assert.ok(Math.abs(r.bpm - 120) <= 0.6, String(r.bpm))
  assert.ok(r.confidence > 0.7)
  assert.equal(estimateBpmFromOnsets([0, 1, 2]), null)
  const r2 = estimateBpmFromOnsets([0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4].map((t) => t + 0.1))!
  assert.ok(Math.abs(r2.bpm - 150) <= 0.6, String(r2.bpm))
})

test('followTempoPatch and rescaleMarkersForTempo', () => {
  assert.deepEqual(followTempoPatch(123.456), { warpEnabled: true, originalBpm: 123.5 })
  const r = rescaleMarkersForTempo([{ src: 1, dst: 1.2 }], 1, 0.5)!
  assert.deepEqual(r, [{ src: 1, dst: 0.6 }])
  assert.equal(rescaleMarkersForTempo(undefined, 1, 2), undefined)
})

test('tempo change then marker rescale keeps the marker audible position consistent (render)', () => {
  const SR = 22050
  const x = new Float32Array(SR * 4)
  x[Math.round(1 * SR)] = 0.8
  // sf 1 -> 0.5 (project tempo doubled): marker dst 1.2 -> 0.6 ; output length 2 s
  const mk = rescaleMarkersForTempo([{ src: 1, dst: 1.2 }], 1, 0.5)!
  const [y] = processPcm([x], SR, { markers: mk, dstSeconds: 2 })
  let at = -1
  for (let i = 0; i < y.length; i++) if (Math.abs(y[i]) > 0.3) { at = i; break }
  assert.ok(Math.abs(at / SR - 0.6) <= 2 / SR, String(at / SR))
})

test('regression: a stretch-4x segment ending inside a sustained tone has no click at its end (the stretch tail is not used)', () => {
  const SR2 = 48000, A = 0.5, f = 220
  const x = new Float32Array(4 * SR2)
  for (let i = 0; i < x.length; i++) x[i] = A * Math.sin((2 * Math.PI * f * i) / SR2)
  const [y] = processPcm([x], SR2, { markers: [{ src: 1, dst: 0.25 }, { src: 1.5, dst: 2.25 }, { src: 3, dst: 3.3 }], dstSeconds: 4 })
  const step = A * ((2 * Math.PI * f) / SR2)
  let worst = 0
  for (let i = Math.round(0.05 * SR2); i < y.length - Math.round(0.05 * SR2); i++) worst = Math.max(worst, Math.abs(y[i + 1] - y[i]))
  assert.ok(worst <= 3 * step, `max step ${(worst / step).toFixed(2)}x the tone's own`)
})

test('processPcm does not render a segment stretched past the limits (the pin is ignored)', () => {
  const SR2 = 8000
  const x = new Float32Array(4 * SR2); x[1 * SR2] = 0.9; x[2 * SR2] = 0.9
  const withBad = processPcm([x], SR2, { markers: [{ src: 1, dst: 3.5 }], dstSeconds: 4 })[0] // 1 s -> 3.5 s of a 4 s clip: last part 3 s -> 0.5 s (ratio 0.17)
  const plain = processPcm([x], SR2, { dstSeconds: 4 })[0]
  assert.deepEqual(Array.from(withBad), Array.from(plain))
})
