import { test } from 'node:test'
import assert from 'node:assert/strict'
import { beatToSec, gridLines, nearestGridSec, normalizeTempoMap, secToBeat, singleTempoMap } from '../src/audio/tempoMap.ts'

test('single tempo: beats and seconds', () => {
  const m = singleTempoMap(120)
  assert.equal(beatToSec(m, 4), 2)
  assert.equal(secToBeat(m, 3), 6)
  assert.equal(nearestGridSec(m, 0.74, 1), 0.5)
  assert.equal(nearestGridSec(m, 0.76, 1), 1)
})
test('tempo change: 120 for 4 beats then 60', () => {
  const m = normalizeTempoMap([{ beat: 4, bpm: 60 }, { beat: 0, bpm: 120 }])
  assert.equal(beatToSec(m, 4), 2)
  assert.equal(beatToSec(m, 6), 4)
  assert.equal(secToBeat(m, 4), 6)
  for (const b of [0, 1.5, 4, 5.25, 9]) assert.ok(Math.abs(secToBeat(m, beatToSec(m, b)) - b) < 1e-9)
  assert.equal(nearestGridSec(m, 2.9, 1), 3) // beat 4.9 -> 5 -> 3 s
  assert.deepEqual(gridLines(m, 1.5, 4, 1), [1.5, 2, 3, 4])
})
test('normalize: fallback, clamp, duplicates', () => {
  assert.deepEqual(normalizeTempoMap(null, 100), [{ beat: 0, bpm: 100 }])
  assert.deepEqual(normalizeTempoMap([{ beat: 2, bpm: 5000 }], 90), [{ beat: 0, bpm: 90 }, { beat: 2, bpm: 999 }])
})
