// Automation lanes (DAW-020, STU-027): the curve maths, recording, and the one scheduling the transport and the export
// share. A fake AudioParam records the events so the ramps can be checked without a browser.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  AUTO_PARAMS, AutomationRecorder, automationSets, fromUnit, insertPoint, mergeRecorded, movePoint, normalizeAutomation, removePoint,
  sampleCurve, scheduleCurve, scheduleGraphAutomation, simplify, toUnit, valueAt, withSetting, writing,
} from '../src/audio/automation.ts'
import type { AutoPoint } from '../src/audio/automation.ts'

type Ev = { kind: string; v?: number; t: number }
function fakeParam() {
  const ev: Ev[] = []
  return {
    ev,
    cancelScheduledValues: (t: number) => { ev.push({ kind: 'cancel', t }) },
    setValueAtTime: (v: number, t: number) => { ev.push({ kind: 'set', v, t }) },
    linearRampToValueAtTime: (v: number, t: number) => { ev.push({ kind: 'ramp', v, t }) },
  } as unknown as AudioParam & { ev: Ev[] }
}

const P = (t: number, v: number): AutoPoint => ({ t, v })

test('valueAt interpolates linearly, holds the ends, and a cutoff interpolates in log', () => {
  const pts = [P(1, 0), P(3, 1)]
  assert.equal(valueAt(pts, 0, 'volume'), 0)
  assert.equal(valueAt(pts, 2, 'volume'), 0.5)
  assert.equal(valueAt(pts, 9, 'volume'), 1)
  assert.equal(valueAt([], 5, 'volume'), 1) // empty = the parameter's default
  const f = [P(0, 100), P(1, 10000)]
  assert.ok(Math.abs(valueAt(f, 0.5, 'filterFreq') - 1000) < 1e-6) // geometric mean
})

test('unit mapping round-trips on linear and log parameters', () => {
  for (const p of AUTO_PARAMS) {
    for (const u of [0, 0.25, 0.5, 1]) assert.ok(Math.abs(toUnit(p.id, fromUnit(p.id, u)) - u) < 1e-9, `${p.id} ${u}`)
  }
  assert.equal(fromUnit('pan', 0.5), 0)
})

test('insert, move and remove keep points sorted, inside range and in order', () => {
  let pts: AutoPoint[] = []
  pts = insertPoint(pts, 'volume', 2, 0.5)
  pts = insertPoint(pts, 'volume', 1, 9) // clamped to 1.5
  pts = insertPoint(pts, 'volume', 3, 0)
  assert.deepEqual(pts, [P(1, 1.5), P(2, 0.5), P(3, 0)])
  pts = insertPoint(pts, 'volume', 2.0004, 0.9) // within 1 ms: replaces
  assert.equal(pts.length, 3)
  assert.equal(pts[1].v, 0.9)
  const moved = movePoint(pts, 'volume', 1, 5, 0.1) // cannot pass its right neighbour
  assert.ok(moved[1].t < moved[2].t)
  assert.deepEqual(removePoint(pts, 0).map((p) => p.t), [2.0004, 3])
})

test('simplify drops collinear points and keeps the corners', () => {
  const line = [P(0, 0), P(1, 0.25), P(2, 0.5), P(3, 0.75), P(4, 1)]
  assert.deepEqual(simplify(line, 'volume'), [P(0, 0), P(4, 1)])
  const tri = [P(0, 0), P(1, 1), P(2, 0)]
  assert.equal(simplify(tri, 'volume').length, 3)
})

test('mergeRecorded replaces the recorded stretch and leaves the rest of the curve alone', () => {
  const old = [P(0, 1), P(10, 1)]
  const rec = [P(4, 1), P(5, 0.2), P(6, 0.2), P(7, 1)]
  const merged = mergeRecorded(old, rec, 'volume', 4, 7)
  assert.ok(Math.abs(valueAt(merged, 2, 'volume') - 1) < 1e-9)
  assert.ok(Math.abs(valueAt(merged, 5.5, 'volume') - 0.2) < 1e-9)
  assert.ok(Math.abs(valueAt(merged, 9, 'volume') - 1) < 1e-9)
})

test('AutomationRecorder thins to the minimum spacing and clamps', () => {
  const r = new AutomationRecorder('pan', 0.05)
  for (let i = 0; i < 100; i++) r.push(i * 0.01, Math.sin(i / 20) * 3) // 10 ms apart, out of range
  assert.ok(r.count <= 21, `kept ${r.count}`)
  assert.ok(r.points.every((p) => p.v >= -1 && p.v <= 1))
  assert.ok(r.result().length <= r.count)
})

test('normalizeAutomation drops odd entries, sorts, clamps and de-duplicates a parameter', () => {
  const n = normalizeAutomation([
    { param: 'volume', points: [{ t: 2, v: 9 }, { t: -1, v: 0.5 }, { t: 'x', v: 1 }, null], enabled: false },
    { param: 'volume', points: [] },
    { param: 'nope', points: [] },
    7,
  ])
  assert.equal(n.length, 1)
  assert.deepEqual(n[0].points, [P(0, 0.5), P(2, 1.5)])
  assert.equal(n[0].enabled, false)
  assert.deepEqual(normalizeAutomation('x'), [])
})

test('scheduleCurve: value at the pass start, a ramp to each point inside the pass, and to its end', () => {
  const p = fakeParam()
  // pass plays timeline [1, 3) starting at ctx 10
  scheduleCurve(p, 'volume', [P(0, 0), P(2, 1), P(4, 0)], 1, 3, 10)
  const sets = p.ev.filter((e) => e.kind !== 'cancel')
  assert.equal(sets[0].kind, 'set')
  assert.equal(sets[0].t, 10)
  assert.ok(Math.abs(sets[0].v! - 0.5) < 1e-9)
  const ramps = sets.filter((e) => e.kind === 'ramp')
  assert.deepEqual(ramps.map((r) => [r.t, r.v]), [[11, 1], [12, 0.5]])
})

test('scheduleCurve of a cutoff sweeps in log steps (monotonic, ending on the value)', () => {
  const p = fakeParam()
  scheduleCurve(p, 'filterFreq', [P(0, 200), P(2, 8000)], 0, 2, 5)
  const ramps = p.ev.filter((e) => e.kind === 'ramp')
  assert.ok(ramps.length >= 8)
  for (let i = 1; i < ramps.length; i++) assert.ok(ramps[i].v! > ramps[i - 1].v!)
  assert.ok(Math.abs(ramps[ramps.length - 1].v! - 8000) < 1e-6)
  // geometric midpoint at the half way step
  const mid = ramps.find((r) => Math.abs(r.t - 6) < 1e-9)!
  assert.ok(Math.abs(mid.v! - Math.sqrt(200 * 8000)) < 1)
})

test('a silenced lane keeps volume at zero; a written parameter is not played back; disabled curves are skipped', () => {
  const lanes = [
    { id: 'a', settings: { muted: true, solo: false, volume: 1 } as never, automation: [{ param: 'volume' as const, points: [P(0, 1), P(1, 1)] }, { param: 'pan' as const, points: [P(0, 0.5)], enabled: false }] },
    { id: 'b', settings: { muted: false, solo: false, volume: 1 } as never, automation: [{ param: 'volume' as const, points: [P(0, 1)] }, { param: 'pan' as const, points: [P(0, -1)] }] },
  ]
  writing.add('b:pan')
  const sets = automationSets(lanes, (s: never) => ((s as { muted: boolean }).muted ? 0 : 1))
  writing.clear()
  assert.equal(sets[0].audible, false)
  assert.equal(sets[0].curves.length, 1)
  assert.deepEqual(sets[1].curves.map((c) => c.param), ['volume'])
  const gain = fakeParam()
  const chan = (g: AudioParam) => ({ volumeGain: { gain: g }, panner: null, eqLow: { gain: fakeParam() }, eqMid: { gain: fakeParam() }, eqHigh: { gain: fakeParam() }, filterNode: { frequency: fakeParam() } }) as never
  const touched = scheduleGraphAutomation([chan(gain), chan(fakeParam())], sets, 0, 1, 2)
  assert.equal(touched.length, 2)
  assert.ok((gain as unknown as { ev: Ev[] }).ev.filter((e) => e.kind !== 'cancel').every((e) => e.v === 0))
})

test('sampleCurve gives the values a render must follow, and withSetting sets one parameter only', () => {
  const s = sampleCurve([P(0, 0), P(2, 1)], 'volume', 0, 2, 0.5)
  assert.deepEqual(s.map((x) => x.v), [0, 0.25, 0.5, 0.75, 1])
  const base = { volume: 1, pan: 0, eq: { low: 0, mid: 0, high: 0 }, filter: { enabled: false, type: 'lowpass', frequency: 22000, resonance: 1 } } as never
  const w = withSetting(base, 'eqMid', 20) as { eq: { low: number; mid: number } }
  assert.equal(w.eq.mid, 12) // clamped to the strip's range
  assert.equal(w.eq.low, 0)
  const f = withSetting(base, 'filterFreq', 800) as { filter: { enabled: boolean; frequency: number } }
  assert.equal(f.filter.enabled, true)
  assert.equal(f.filter.frequency, 800)
})
