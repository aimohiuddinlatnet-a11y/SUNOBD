// Pro mixer DSP kernels (audio/mixPro/proDsp.ts): gate/expander, sidechain compressor, look-ahead true-peak limiter,
// BS.1770 loudness. The kernels are evaluated from the same source text the AudioWorklet loads.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { DYN_PARAM_DEFS, MASTER_PARAM_DEFS, limiterLatencyFrames, loadKernels, proWorkletSource } from '../src/audio/mixPro/proDsp.ts'
import type { DynParams } from '../src/audio/mixPro/proDsp.ts'

const K = loadKernels()
const FS = 48000
const db = (x: number): number => 20 * Math.log10(Math.max(x, 1e-12))
const lin = (d: number): number => 10 ** (d / 20)

function sine(f: number, ampDb: number, sec: number, phase = 0): Float32Array {
  const n = Math.round(sec * FS), x = new Float32Array(n), a = lin(ampDb)
  for (let i = 0; i < n; i++) x[i] = a * Math.sin(2 * Math.PI * f * i / FS + phase)
  return x
}
function rms(x: Float32Array, from: number, to: number): number {
  let s = 0
  for (let i = from; i < to; i++) s += x[i] * x[i]
  return Math.sqrt(s / (to - from))
}
const sec = (s: number): number => Math.round(s * FS)
function dyn(over: Partial<DynParams>): DynParams {
  const p = Object.fromEntries(DYN_PARAM_DEFS.map((d) => [d.name, d.def])) as unknown as DynParams
  return { ...p, ...over }
}
function runDyn(p: DynParams, l: Float32Array, key: Float32Array | null = null): Float32Array {
  const k = new K.DynKernel(FS)
  k.configure(p)
  const out = new Float32Array(l.length), outR = new Float32Array(l.length)
  k.process(l, l, key, key, out, outR, l.length)
  return out
}

test('the worklet module source declares both processors, every parameter and the shared kernels', () => {
  const src = proWorkletSource()
  assert.match(src, /registerProcessor\('l23-dyn'/)
  assert.match(src, /registerProcessor\('l23-master'/)
  for (const d of [...DYN_PARAM_DEFS, ...MASTER_PARAM_DEFS]) assert.ok(src.includes(`"${d.name}"`), d.name)
  assert.ok(src.includes('function DynKernel') && src.includes('function Limiter') && src.includes('function LoudnessMeter'))
})

test('gate / expander: steady-state attenuation follows (thr - level) * (ratio - 1), is capped by the range and 0 above the threshold', () => {
  const rows: string[] = []
  const cases: [number, number][] = [[-20, 0], [-40.5, 1.5], [-55, 45], [-50, 30], [-70, 60], [-85, 60]]
  for (const [lvl, expectAtt] of cases) {
    const x = sine(1000, lvl, 1.5)
    const y = runDyn(dyn({ gateOn: 1, gateThr: -40, gateRatio: 4, gateRange: 60, gateRel: 30, gateHold: 0 }), x)
    const att = db(rms(x, sec(1), sec(1.5))) - db(rms(y, sec(1), sec(1.5)))
    rows.push(`level ${lvl} dBFS: ${att.toFixed(2)} dB (expected ${expectAtt})`)
    assert.ok(Math.abs(att - expectAtt) < 0.35, rows.at(-1))
  }
  console.log('gate steady state\n  ' + rows.join('\n  '))
})

test('gate: opens within the attack time, holds, and closes with the release time', () => {
  // 0.3 s of silence-level noise floor tone at -70 dB then a -10 dB burst for 0.4 s, then back
  const n = sec(1.5), x = new Float32Array(n)
  const lo = sine(1000, -70, 1.5), hi = sine(1000, -10, 1.5)
  for (let i = 0; i < n; i++) x[i] = i >= sec(0.3) && i < sec(0.7) ? hi[i] : lo[i]
  const y = runDyn(dyn({ gateOn: 1, gateThr: -40, gateRatio: 100, gateRange: 40, gateAtk: 2, gateHold: 100, gateRel: 80 }), x)
  const env = (a: number, b: number): number => db(rms(y, sec(a), sec(b))) - db(rms(x, sec(a), sec(b)))
  assert.ok(env(0.22, 0.29) < -36 && env(0.22, 0.29) > -41, `closed: ${env(0.22, 0.29)}`)
  assert.ok(env(0.35, 0.65) > -0.2, `open: ${env(0.35, 0.65)}`)
  // hold: right after the burst (100 ms) still open, then the release brings it down by the range
  assert.ok(env(0.705, 0.79) > -1, `hold: ${env(0.705, 0.79)}`)
  assert.ok(env(1.2, 1.5) < -39, `closed again: ${env(1.2, 1.5)}`)
  // opening time: gain reaches -3 dB of the way within a few attack constants
  let opened = -1
  const g = (i: number): number => Math.abs(y[i]) / Math.max(Math.abs(x[i]), 1e-9)
  for (let i = sec(0.3); i < sec(0.35); i++) if (Math.abs(x[i]) > 0.05 && g(i) > 0.7) { opened = (i - sec(0.3)) / FS; break }
  assert.ok(opened >= 0 && opened < 0.02, `opened after ${opened} s`)
})

test('compressor: static curve (thr -24, ratio 4): gain 0 below, -(over)*(1-1/ratio) above, makeup adds', () => {
  const rows: string[] = []
  for (const [lvl, expect] of [[-40, 0], [-24, 0], [-12, -9], [-3, -15.75]] as [number, number][]) {
    const x = sine(1000, lvl, 2)
    const y = runDyn(dyn({ compOn: 1, compThr: -24, compRatio: 4, compAtk: 1, compRel: 50 }), x)
    const gr = db(rms(y, sec(1.5), sec(2))) - db(rms(x, sec(1.5), sec(2)))
    rows.push(`level ${lvl}: ${gr.toFixed(2)} dB (expected ${expect})`)
    assert.ok(Math.abs(gr - expect) < 0.3, rows.at(-1))
  }
  const x = sine(1000, -12, 2)
  const m = runDyn(dyn({ compOn: 1, compThr: -24, compRatio: 4, compMakeup: 6 }), x)
  assert.ok(Math.abs(db(rms(m, sec(1.5), sec(2))) - db(rms(x, sec(1.5), sec(2))) - (-9 + 6)) < 0.3)
  // a soft knee bends the curve around the threshold: 1 dB below the knee centre the gain is already under 0
  const kx = sine(1000, -24, 2)
  const ky = runDyn(dyn({ compOn: 1, compThr: -24, compRatio: 4, compKnee: 12 }), kx)
  const kg = db(rms(ky, sec(1.5), sec(2))) - db(rms(kx, sec(1.5), sec(2)))
  assert.ok(kg < -0.5 && kg > -1.5, `knee at threshold: ${kg} (expected about ${-(0.75 * 36) / 24})`)
  console.log('compressor static\n  ' + rows.join('\n  '))
})

test('sidechain: a key burst on another lane ducks the carrier by (key - thr) * (1 - 1/ratio); no key, no ducking; attack and release times', () => {
  const n = sec(2.5)
  const carrier = sine(220, -20, 2.5)
  const key = new Float32Array(n)
  const burst = sine(80, -6, 2.5)
  for (let i = sec(0.5); i < sec(1.5); i++) key[i] = burst[i]
  const p = dyn({ compOn: 1, keyExt: 1, compThr: -30, compRatio: 8, compAtk: 5, compRel: 120 })
  const y = runDyn(p, carrier, key)
  const level = (a: number, b: number): number => db(rms(y, sec(a), sec(b))) - db(rms(carrier, sec(a), sec(b)))
  const expected = -(-6 + 30) * (1 - 1 / 8)
  assert.ok(Math.abs(level(1.2, 1.45) - expected) < 0.6, `duck ${level(1.2, 1.45)} vs ${expected}`)
  assert.ok(Math.abs(level(0.1, 0.45)) < 0.05, 'before the key')
  assert.ok(Math.abs(level(2.2, 2.5)) < 0.1, 'after the release')
  // with the key not selected the carrier (-20 dBFS, above the -30 threshold) is compressed by itself instead
  const self = runDyn({ ...p, keyExt: 0 }, carrier, key)
  const selfGr = db(rms(self, sec(1), sec(2))) - db(rms(carrier, sec(1), sec(2)))
  assert.ok(Math.abs(selfGr - -(10 * (1 - 1 / 8))) < 0.4, `self ${selfGr}`)
  // time to reach 63 % of the duck after the key starts (attack 5 ms + the 10 ms detector)
  const env = (i: number): number => db(Math.max(...Array.from(y.subarray(i, i + 220)).map(Math.abs))) - db(lin(-20))
  let t63 = -1
  for (let i = sec(0.5); i < sec(0.7); i += 24) if (env(i) < expected * 0.63) { t63 = (i - sec(0.5)) * 1000 / FS; break }
  assert.ok(t63 > 1 && t63 < 40, `attack to 63 %: ${t63} ms`)
  console.log(`sidechain duck ${level(1.2, 1.45).toFixed(2)} dB (expected ${expected.toFixed(2)}), 63 % attack ${t63.toFixed(1)} ms`)
})

/** An independent 8x true-peak measurement: 128-tap windowed-sinc, not the detector under test. */
function trueMax(x: Float32Array): number {
  let m = 0
  const T = 32, R = 8
  for (let i = T; i < x.length - T; i++) {
    for (let p = 0; p < R; p++) {
      const f = p / R
      let s = 0
      for (let k = -T + 1; k <= T; k++) {
        const t = f - k
        const sinc = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t)
        s += x[i + k] * sinc * (0.5 + 0.5 * Math.cos(Math.PI * t / T))
      }
      m = Math.max(m, Math.abs(s))
    }
  }
  return m
}

test('limiter: latency is look-ahead + 6 samples, a signal under the ceiling passes unchanged', () => {
  const lim = new K.Limiter(FS, 5)
  assert.equal(lim.latency, limiterLatencyFrames(FS))
  const x = new Float32Array(2000)
  x[100] = 0.4
  const o = new Float32Array(2000), o2 = new Float32Array(2000)
  lim.process(x, x, o, o2, 2000, -1, 100, true)
  assert.equal(o.findIndex((v) => v > 0.39), 100 + lim.latency)
  assert.ok(Math.abs(o[100 + lim.latency] - 0.4) < 1e-6)
})

test('limiter: sample peak never exceeds the ceiling, true peak stays within 0.15 dB of it (independent 8x measurement)', () => {
  const rows: string[] = []
  for (const ceil of [-1, -3, -0.3]) {
    // a loud mix-like signal: two sines plus a few hot intersample bursts, +6 dBFS before the limiter
    const n = sec(1.5), x = new Float32Array(n)
    const a = sine(997, 3, 1.5), b = sine(5000, -2, 1.5, 0.3), c = sine(12000, -6, 1.5, 1.1)
    for (let i = 0; i < n; i++) x[i] = a[i] * (i > sec(0.5) && i < sec(0.9) ? 1.6 : 0.5) + b[i] * 0.6 + c[i] * 0.5
    const lim = new K.Limiter(FS, 5)
    const o = new Float32Array(n), o2 = new Float32Array(n)
    lim.process(x, x, o, o2, n, ceil, 80, true)
    let sp = 0
    for (let i = 0; i < n; i++) sp = Math.max(sp, Math.abs(o[i]))
    const tp = trueMax(o.subarray(sec(0.05)))
    rows.push(`ceiling ${ceil}: in sample peak ${db(Math.max(...x.map(Math.abs))).toFixed(2)} dBFS -> out sample peak ${db(sp).toFixed(3)} dBFS, true peak ${db(tp).toFixed(3)} dBTP, max gr ${db(lim.grMin).toFixed(2)} dB`)
    assert.ok(sp <= lin(ceil) + 1e-6, rows.at(-1))
    assert.ok(db(tp) <= ceil + 0.15, rows.at(-1))
  }
  console.log('limiter\n  ' + rows.join('\n  '))
})

test('limiter: the gain recovers with the release time and the quiet part after a peak is not left attenuated', () => {
  const n = sec(3), x = sine(300, -20, 3)
  for (let i = sec(0.5); i < sec(0.5) + 200; i++) x[i] = 1.8 * Math.sign(Math.sin(i))
  const lim = new K.Limiter(FS, 5), o = new Float32Array(n), o2 = new Float32Array(n)
  lim.process(x, x, o, o2, n, -1, 100, true)
  const lat = lim.latency
  const diff = (a: number, b: number): number => db(rms(o, sec(a) + lat, sec(b) + lat)) - db(rms(x, sec(a), sec(b)))
  assert.ok(diff(0.55, 0.65) < -1.5, `just after: ${diff(0.55, 0.65)}`)
  assert.ok(Math.abs(diff(2.4, 2.9)) < 0.05, `recovered: ${diff(2.4, 2.9)}`)
})

test('K-weighting coefficients equal the BS.1770 / libebur128 values at 48 kHz', () => {
  const k = new K.KWeight(48000)
  const near = (a: number, b: number): void => assert.ok(Math.abs(a - b) < 1e-8, `${a} vs ${b}`)
  near(k.b[0], 1.53512485958697); near(k.b[1], -2.69169618940638); near(k.b[2], 1.19839281085285)
  near(k.a[0], -1.69065929318241); near(k.a[1], 0.73248077421585)
  near(k.a2[0], -1.99004745483398); near(k.a2[1], 0.99007225036621)
})

function stereo(x: Float32Array): Float32Array[] { return [x, x] }
function concat(parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0))
  let o = 0
  for (const p of parts) { out.set(p, o); o += p.length }
  return out
}

test('loudness: 1 kHz at -23 dBFS in both channels reads -23.0 LUFS (EBU Tech 3341 style), momentary and short-term agree', () => {
  const r = K.measureLoudness(stereo(sine(1000, -23, 12)), FS)
  assert.ok(Math.abs(r.integrated - -23) < 0.1, `integrated ${r.integrated}`)
  assert.ok(Math.abs(r.momentaryMax - -23) < 0.1, `momentary ${r.momentaryMax}`)
  assert.ok(Math.abs(r.shortTermMax - -23) < 0.1, `short-term ${r.shortTermMax}`)
  const r48 = K.measureLoudness(stereo(sine(1000, -14, 5)), FS)
  assert.ok(Math.abs(r48.integrated - -14) < 0.1)
  // 44.1 kHz: the filters are recomputed for the rate
  const n = 44100 * 6, y = new Float32Array(n)
  for (let i = 0; i < n; i++) y[i] = lin(-23) * Math.sin(2 * Math.PI * 1000 * i / 44100)
  const r441 = K.measureLoudness([y, y], 44100)
  assert.ok(Math.abs(r441.integrated - -23) < 0.1, `44.1k ${r441.integrated}`)
  console.log(`loudness -23 dBFS stereo sine: integrated ${r.integrated.toFixed(3)}, momentary ${r.momentaryMax.toFixed(3)}, short-term ${r.shortTermMax.toFixed(3)}, 44.1k ${r441.integrated.toFixed(3)} LUFS`)
})

test('loudness: channels add in power (one channel at -23 reads -26 LUFS) and the gates remove silence and the quiet part', () => {
  const one = K.measureLoudness([sine(1000, -23, 8), new Float32Array(sec(8))], FS)
  assert.ok(Math.abs(one.integrated - -26.01) < 0.1, `one channel ${one.integrated}`)
  // absolute gate (-70 LUFS): a long silent-ish part does not change the reading
  const abs = K.measureLoudness(stereo(concat([sine(1000, -23, 10), sine(1000, -80, 20)])), FS)
  assert.ok(Math.abs(abs.integrated - -23) < 0.1, `absolute gate ${abs.integrated}`)
  // relative gate (-10 LU): the second half at -40 is dropped, the result is the first half's -20 LUFS
  const rel = K.measureLoudness(stereo(concat([sine(1000, -20, 10), sine(1000, -40, 10)])), FS)
  assert.ok(Math.abs(rel.integrated - -20) < 0.1, `relative gate ${rel.integrated}`)
  // two parts inside 10 LU of each other average in energy
  const mix = K.measureLoudness(stereo(concat([sine(1000, -26, 12), sine(1000, -20, 12)])), FS)
  const expected = 10 * Math.log10((10 ** -2.6 + 10 ** -2.0) / 2)
  assert.ok(Math.abs(mix.integrated - expected) < 0.15, `average ${mix.integrated} vs ${expected}`)
})

test('true-peak meter: a fs/4 sine at 45 degrees has -3.01 dBFS samples but 0 dBTP', () => {
  const x = sine(FS / 4, 0, 1, Math.PI / 4)
  const r = K.measureLoudness(stereo(x), FS)
  assert.ok(Math.abs(r.samplePeak - -3.01) < 0.02, `sample peak ${r.samplePeak}`)
  assert.ok(Math.abs(r.truePeak - 0) < 0.15, `true peak ${r.truePeak}`)
  console.log(`true peak of fs/4 sine at 45 deg: sample ${r.samplePeak.toFixed(3)} dBFS, true ${r.truePeak.toFixed(3)} dBTP`)
})
