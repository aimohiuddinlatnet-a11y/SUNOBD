// Audio recording maths (STU-013/014/015, DAW-008): count-in, take windows, loopback latency from a synthetic click,
// feedback detection, and the WAV a take is saved as. No audio device: signals are synthesized.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  assembleCapture, barSeconds, clampCountIn, clampPreRoll, countInClicks, countInSeconds, coveredUntil, detectFeedback, detectOnset,
  LATENCY_KEY, loopTakes, looksLikeHeadphones, measureLatency, pcmToWav, peakOf, readLatencyMs, takeFrames, writeLatencyMs,
} from '../src/audio/recordingMath.ts'

const SR = 48000

test('count-in is 1, 2 or 4 bars (or off); anything else is one bar (B-D5)', () => {
  assert.equal(clampCountIn(2), 2)
  assert.equal(clampCountIn(4), 4)
  assert.equal(clampCountIn(0), 0)
  assert.equal(clampCountIn(3), 1)
  assert.equal(clampCountIn('x'), 1)
  assert.equal(countInClicks(2, 120).length, 8)
  assert.equal(countInClicks(4, 90).length, 16)
  assert.equal(countInSeconds(1, 120), 2)
  assert.equal(countInSeconds(2, 120), 4)
  assert.equal(countInSeconds(4, 120), 8)
  assert.equal(barSeconds(60), 4)
  const c = countInClicks(2, 120)
  assert.deepEqual(c.map((x) => x.accent), [true, false, false, false, true, false, false, false])
  assert.ok(Math.abs(c[7].offsetSec - 3.5) < 1e-9)
  assert.equal(clampPreRoll(2), 2)
  assert.equal(clampPreRoll(3), 0)
})

test('assembleCapture cuts exactly [start, end), fills gaps with silence, tolerates overlap and disorder', () => {
  const a = { frame: 100, data: Float32Array.from([1, 2, 3, 4]) }
  const b = { frame: 104, data: Float32Array.from([5, 6]) }
  const c = { frame: 110, data: Float32Array.from([9, 9]) }
  const out = assembleCapture([c, b, a], 102, 112)
  assert.equal(out.length, 10)
  assert.deepEqual([...out], [3, 4, 5, 6, 0, 0, 0, 0, 9, 9])
  assert.equal(coveredUntil([a, b, c], 100), 106)
  assert.equal(coveredUntil([a, b, c], 110), 112)
  assert.equal(assembleCapture([a], 50, 40).length, 0)
})

test('takeFrames puts the take start `latency` after the punch-in and keeps its length', () => {
  const f = takeFrames(2.0, 6.0, 0.0375, SR)
  assert.equal(f.startFrame, Math.round(2.0375 * SR))
  assert.equal(f.endFrame - f.startFrame, Math.round(4 * SR))
})

test('loopTakes: one take per pass, first one from the punch-in, last one cut at stop', () => {
  // loop [2,6) = 4 s; punch-in at timeline 3 heard at ctx 10; stop at ctx 20.5
  const takes = loopTakes(3, 2, 6, 10, 20.5)
  assert.equal(takes.length, 3)
  assert.deepEqual(takes.map((t) => t.timelineStart), [3, 2, 2])
  assert.deepEqual(takes.map((t) => [t.startCtx, t.endCtx]), [[10, 13], [13, 17], [17, 20.5]])
  // a stop right after a wrap leaves no sliver take
  assert.equal(loopTakes(2, 2, 6, 10, 18.01).length, 2)
  assert.deepEqual(loopTakes(2, 2, 2, 10, 20), [])
})

/** A click: a short decaying burst starting at sample `at` of a silent buffer, over a little noise. */
function clickSignal(len: number, at: number, amp = 0.8): Float32Array {
  const x = new Float32Array(len)
  for (let i = 0; i < len; i++) x[i] = 0.001 * Math.sin(i * 12.9898)
  for (let i = 0; i < 200 && at + i < len; i++) x[at + i] += amp * Math.exp(-i / 40) * Math.sin(i * 0.9)
  return x
}

test('detectOnset finds the first sample of a click within a couple of samples', () => {
  const x = clickSignal(4800, 1234)
  const on = detectOnset(x)
  assert.ok(Math.abs(on - 1234) <= 3, `onset ${on}`)
  assert.equal(detectOnset(new Float32Array(1000)), -1)
  assert.equal(detectOnset(clickSignal(100, 50, 0.001)), -1)
})

test('measureLatency recovers a known 37.5 ms roundtrip from five clicks, in the audio clock\'s frames', () => {
  const lat = 0.0375
  const captureStart = Math.round(1.9 * SR)
  const clickCtx = [2.0, 2.5, 3.0, 3.5, 4.0]
  const len = Math.round(2.6 * SR)
  const cap = new Float32Array(len)
  for (const c of clickCtx) {
    const click = clickSignal(len, Math.round((c + lat) * SR) - captureStart)
    for (let i = 0; i < len; i++) cap[i] += click[i]
  }
  const r = measureLatency(cap, captureStart, clickCtx, SR)
  assert.equal(r.problem, '')
  assert.equal(r.missed, 0)
  assert.equal(r.samples.length, 5)
  assert.ok(Math.abs(r.latencySec! - lat) < 0.0005, `measured ${r.latencySec}`)
})

test('measureLatency reports nothing heard, and unstable clicks', () => {
  const silent = measureLatency(new Float32Array(SR), 0, [0.1, 0.3], SR)
  assert.equal(silent.problem, 'none')
  assert.equal(silent.latencySec, null)
  assert.equal(silent.missed, 2)
  // clicks that arrive 10 ms later each time are not one latency
  const len = 2 * SR
  const cap = new Float32Array(len)
  const lats = [0.02, 0.03, 0.04]
  const ctx = [0.2, 0.7, 1.2]
  ctx.forEach((c, k) => { const cl = clickSignal(len, Math.round((c + lats[k]) * SR)); for (let i = 0; i < len; i++) cap[i] += cl[i] })
  const r = measureLatency(cap, 0, ctx, SR)
  assert.equal(r.problem, 'unstable')
  assert.ok(r.spreadSec > 0.015)
})

test('the latency offset is stored per input device and ignores junk', () => {
  const mem: Record<string, string> = {}
  const store = { getItem: (k: string) => mem[k] ?? null, setItem: (k: string, v: string) => { mem[k] = v } }
  assert.equal(readLatencyMs(store, 'dev1'), null)
  writeLatencyMs(store, 'dev1', 37.456)
  writeLatencyMs(store, 'dev2', 12)
  assert.equal(readLatencyMs(store, 'dev1'), 37.46)
  assert.equal(readLatencyMs(store, 'dev2'), 12)
  mem[LATENCY_KEY] = '{not json'
  assert.equal(readLatencyMs(store, 'dev1'), null)
  mem[LATENCY_KEY] = JSON.stringify({ a: -5, b: 5000, c: 'x' })
  assert.equal(readLatencyMs(store, 'a'), null)
  assert.equal(readLatencyMs(store, 'b'), null)
  assert.equal(readLatencyMs(store, 'c'), null)
})

test('feedback guard: runaway at full scale or a steady climb trips it; a clap or a held note does not', () => {
  const blocks = 40
  assert.equal(detectFeedback(new Array(blocks).fill(0.95)), true)
  // exponential growth from -50 dB: a microphone hearing its monitor
  const grow = Array.from({ length: blocks }, (_, i) => Math.min(0.9, 0.005 * Math.pow(1.2, i)))
  assert.equal(detectFeedback(grow), true)
  const clap = Array.from({ length: blocks }, (_, i) => (i === 20 ? 0.95 : i > 20 ? 0.95 * Math.pow(0.8, i - 20) : 0.01))
  assert.equal(detectFeedback(clap), false)
  assert.equal(detectFeedback(new Array(blocks).fill(0.3)), false)
  assert.equal(detectFeedback([0.99, 0.99]), false)
})

test('headphone names are recognised', () => {
  assert.equal(looksLikeHeadphones('Headphones (Realtek)'), true)
  assert.equal(looksLikeHeadphones('Speakers (Realtek)'), false)
  assert.equal(looksLikeHeadphones('AirPods Pro'), true)
})

test('pcmToWav writes a mono 16-bit RIFF that reads back to the samples', async () => {
  const x = Float32Array.from({ length: 480 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 1000 * i) / SR))
  const blob = pcmToWav(x, SR)
  const b = new DataView(await blob.arrayBuffer())
  assert.equal(String.fromCharCode(b.getUint8(0), b.getUint8(1), b.getUint8(2), b.getUint8(3)), 'RIFF')
  assert.equal(b.getUint32(24, true), SR)
  assert.equal(b.getUint16(22, true), 1)
  assert.equal(b.getUint32(40, true), 960)
  assert.equal(blob.size, 44 + 960)
  let maxErr = 0
  for (let i = 0; i < x.length; i++) maxErr = Math.max(maxErr, Math.abs(b.getInt16(44 + i * 2, true) / 32768 - x[i]))
  assert.ok(maxErr < 1e-4, `max error ${maxErr}`)
  assert.ok(Math.abs(peakOf(x) - 0.5) < 1e-3)
})
