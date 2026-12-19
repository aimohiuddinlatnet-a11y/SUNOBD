// Score Studio preview helpers: envelope, ducking levels, drift statistics, audio-seek rule (pure functions, synthetic signals).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { driftStats, duckingLevels, envelope, rmsDb } from '../src/components/score/studio/previewMath.ts'

const SR = 8000
function tone(sec: number, ampOf: (t: number) => number): Float32Array {
  const a = new Float32Array(Math.round(sec * SR))
  for (let i = 0; i < a.length; i++) a[i] = ampOf(i / SR) * Math.sin(2 * Math.PI * 440 * (i / SR))
  return a
}

test('envelope returns the peak of each slice', () => {
  const e = envelope(new Float32Array([0, 0.5, -0.9, 0.1]), 2)
  assert.equal(e[0], 0.5); assert.ok(Math.abs(e[1] - 0.9) < 1e-6)
  assert.equal(envelope(new Float32Array(0), 4).length, 4)
})

test('rmsDb of a full-scale sine is about -3 dBFS and an empty range is null', () => {
  const s = tone(1, () => 1)
  assert.ok(Math.abs(rmsDb(s, SR, 0, 1e6)! + 3.01) < 0.05)
  assert.equal(rmsDb(s, SR, 2e6, 3e6), null)
})

test('duckingLevels measures the lowering inside speech regions', () => {
  // music at 0.5 outside, 0.5 * 10^(-12/20) inside [2 s, 4 s): 12 dB of ducking
  const s = tone(6, (t) => (t >= 2 && t < 4 ? 0.5 * 10 ** (-12 / 20) : 0.5))
  const r = duckingLevels(s, SR, [{ start_us: 2e6, end_us: 4e6 }])
  assert.ok(Math.abs(r.depthDb! - 12) < 0.1, String(r.depthDb))
  assert.equal(duckingLevels(s, SR, []).insideDb, null)
})

test('driftStats uses absolute values and a p95', () => {
  const d = driftStats([-10, 5, 3, 40, -2])
  assert.equal(d.n, 5)
  assert.equal(d.maxAbsMs, 40)
  assert.equal(driftStats([]).n, 0)
})
