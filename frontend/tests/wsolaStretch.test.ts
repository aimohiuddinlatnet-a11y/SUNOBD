// A-D01 / B-D4: transient-aware time stretch, measured on click and tone fixtures (offline, no Web Audio).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { detectOnsets, stretchPcm } from '../src/audio/wsolaStretch.ts'

const SR = 44100
function clicks(bpm: number, seconds: number): Float32Array {
  const x = new Float32Array(Math.round(SR * seconds))
  for (let t = 0; t < seconds - 0.01; t += 60 / bpm) x[Math.round(t * SR)] = 0.8
  return x
}
function firstCrossings(y: Float32Array, minGapSec: number): number[] {
  let m = 0
  for (const v of y) m = Math.max(m, Math.abs(v))
  const out: number[] = []
  for (let i = 0; i < y.length; i++) if (Math.abs(y[i]) > 0.1 * m) { out.push(i / SR); i += Math.round(minGapSec * SR) }
  return out
}

for (const [label, f] of [['90 BPM', 0.75], ['150 BPM', 1.25], ['60 BPM', 0.5], ['180 BPM', 1.5]] as const) {
  test(`click train 120 BPM -> ${label} (factor ${f}): no click lost, every onset within 2 ms, exact length`, () => {
    const x = clicks(120, 6)
    const y = stretchPcm([x], SR, f)[0]
    assert.equal(y.length, Math.round(x.length / f))
    const found = firstCrossings(y, 0.25 / f)
    const ideal: number[] = []
    for (let t = 0; t < 5.99; t += 0.5) ideal.push(t / f)
    assert.equal(found.length, ideal.length, `clicks ${found.length}/${ideal.length}`)
    for (let i = 0; i < ideal.length; i++) assert.ok(Math.abs(found[i] - ideal[i]) < 0.002, `click ${i}: ${found[i]} vs ${ideal[i]}`)
  })
}

test('sustained tone: pitch kept (< 5 cents), the full stretched length is sounding (A-D01: 41 ms short)', () => {
  for (const f of [0.75, 1.25, 0.5, 2]) {
    const n = SR * 3
    const x = new Float32Array(n)
    for (let i = 0; i < n; i++) x[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SR)
    const y = stretchPcm([x], SR, f)[0]
    assert.equal(y.length, Math.round(n / f))
    let last = y.length - 1
    while (last > 0 && Math.abs(y[last]) < 0.02) last--
    // the tone is sounding to within one wave period of the end (a zero crossing can sit on the last sample)
    assert.ok(y.length - last < 200, `silent tail ${(y.length - last) / SR} s at f=${f}`)
    let zc = 0, first = -1, lastZc = -1
    for (let i = Math.floor(y.length * 0.1); i < Math.floor(y.length * 0.9); i++) if (y[i - 1] < 0 && y[i] >= 0) { zc++; if (first < 0) first = i; lastZc = i }
    const hz = ((zc - 1) * SR) / (lastZc - first)
    const cents = 1200 * Math.log2(hz / 440)
    assert.ok(Math.abs(cents) < 5, `pitch error ${cents} cents at f=${f}`)
    // level kept (peak and no dropouts mid-signal)
    let peak = 0
    for (let i = 4096; i < y.length - 4096; i++) peak = Math.max(peak, Math.abs(y[i]))
    assert.ok(peak > 0.45 && peak < 0.55)
  }
})

test('tone bursts: attack stays in place, the burst is not smeared before its onset', () => {
  const n = SR * 4
  const x = new Float32Array(n)
  for (let b = 0; b < 4; b++) for (let i = 0; i < SR * 0.3; i++) x[Math.round(b * SR + 0.1 * SR) + i] = 0.6 * Math.sin((2 * Math.PI * 330 * i) / SR)
  const y = stretchPcm([x], SR, 0.75)[0]
  for (let b = 0; b < 4; b++) {
    const idealOnset = (b + 0.1) / 0.75
    // nothing audible 3 ms before the ideal onset, signal present 5 ms after
    let before = 0, after = 0
    for (let i = Math.round((idealOnset - 0.02) * SR); i < Math.round((idealOnset - 0.003) * SR); i++) before = Math.max(before, Math.abs(y[i]))
    for (let i = Math.round((idealOnset + 0.003) * SR); i < Math.round((idealOnset + 0.01) * SR); i++) after = Math.max(after, Math.abs(y[i]))
    assert.ok(before < 0.02, `burst ${b} pre-echo ${before}`)
    assert.ok(after > 0.2, `burst ${b} attack missing ${after}`)
  }
})

test('stereo channels stay phase locked, mono and tiny inputs are handled, factor 1 copies', () => {
  const n = SR
  const l = new Float32Array(n), r = new Float32Array(n)
  for (let i = 0; i < n; i++) { l[i] = 0.4 * Math.sin(i * 0.05); r[i] = -l[i] }
  const [yl, yr] = stretchPcm([l, r], SR, 1.3)
  for (let i = 0; i < yl.length; i++) assert.ok(Math.abs(yl[i] + yr[i]) < 1e-6)
  assert.equal(stretchPcm([new Float32Array(10)], SR, 2)[0].length, 5)
  assert.equal(stretchPcm([new Float32Array(0)], SR, 2)[0].length, 1)
  const same = stretchPcm([l], SR, 1)[0]
  assert.deepEqual(same, l)
  assert.notEqual(same, l)
})

test('detectOnsets finds each click within 1 ms and nothing in a steady tone', () => {
  const o = detectOnsets(clicks(120, 4), SR)
  assert.equal(o.length, 8)
  o.forEach((p, i) => assert.ok(Math.abs(p / SR - i * 0.5) < 0.001))
  const tone = new Float32Array(SR * 2)
  for (let i = 0; i < tone.length; i++) tone[i] = 0.5 * Math.sin(i * 0.06)
  assert.deepEqual(detectOnsets(tone, SR), [0])
})
