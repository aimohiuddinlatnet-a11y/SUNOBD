// E-01 compressor nominal ratio / no gain below threshold, E-03 constant-power pan, E-02 deterministic reverb impulse.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { compressorGain, hardKneeMakeup, stripKnee } from '../src/audio/dynamicsCurve.ts'
import { panCurves, panGains } from '../src/audio/panLaw.ts'
import { mulberry32, seededReverbData } from '../src/audio/reverbImpulse.ts'

const db = (g: number): number => 20 * Math.log10(g)
/** Net gain of the strip compressor as the mixer now builds it: node curve (hard knee) x trim 1 / hardKneeMakeup. */
const netGainDb = (thr: number, ratio: number, level: number): number =>
  db(compressorGain(thr, stripKnee(ratio), ratio, level) / hardKneeMakeup(thr, ratio))

test('E-01: no level change below the threshold at any ratio (was +1.4..+4.1 dB)', () => {
  for (const ratio of [1, 2, 4, 8, 20]) {
    for (const thr of [-48, -24, -12]) {
      for (const level of [-90, -60, thr - 6]) {
        assert.ok(Math.abs(netGainDb(thr, ratio, level)) < 1e-6, `r${ratio} thr${thr} lvl${level}: ${netGainDb(thr, ratio, level)}`)
      }
    }
  }
})

test('E-01: above the threshold the nominal ratio is reached (output slope 1/ratio, 0 dB gain at the threshold)', () => {
  const table: string[] = []
  for (const ratio of [2, 4, 8, 20]) {
    const thr = -24
    assert.ok(Math.abs(netGainDb(thr, ratio, thr)) < 1e-6)
    const a = -12, b = -3
    const outA = a + netGainDb(thr, ratio, a), outB = b + netGainDb(thr, ratio, b)
    const effective = (b - a) / (outB - outA)
    table.push(`ratio ${ratio}: effective ${effective.toFixed(3)}:1`)
    assert.ok(Math.abs(effective - ratio) / ratio < 0.005, table.join('; '))
  }
})

test('E-01: lowering the threshold never makes a loud signal louder (was +3.4 dB at -36)', () => {
  let last = Infinity
  for (const thr of [0, -12, -24, -36, -48]) {
    const g = netGainDb(thr, 4, -12)
    assert.ok(g <= 1e-9 && g <= last + 1e-9, `thr ${thr}: ${g}`)
    last = g
  }
})

test('E-03: pan is constant power, centre is unity, hard pan has one silent side and +3 dB (not +6)', () => {
  const c = panGains(0)
  assert.ok(Math.abs(c.l - 1) < 1e-12 && Math.abs(c.r - 1) < 1e-12)
  const hl = panGains(-1), hr = panGains(1)
  assert.ok(Math.abs(hl.r) < 1e-12 && Math.abs(hr.l) < 1e-12)
  assert.ok(Math.abs(db(hl.l) - 3.0103) < 1e-3, `${db(hl.l)}`)
  for (let p = -1; p <= 1.0001; p += 0.125) {
    const g = panGains(p)
    assert.ok(Math.abs(g.l * g.l + g.r * g.r - 2) < 1e-12, `power at ${p}`)
  }
  // dual-mono clip at hard left: total power (L^2 + R^2) equals the centre's, where the StereoPanner gave 2x (+6 dB peak)
  const centre = 2 * c.l ** 2, hard = hl.l ** 2 + hl.r ** 2
  assert.ok(Math.abs(centre - hard) < 1e-12)
  // symmetric
  const a = panGains(-0.5), b = panGains(0.5)
  assert.ok(Math.abs(a.l - b.r) < 1e-12 && Math.abs(a.r - b.l) < 1e-12)
  assert.deepEqual(panGains(NaN), panGains(0))
  assert.deepEqual(panGains(5), panGains(1))
})

test('E-03: the lookup curves the pan stage uses are the law, with the centre sample exactly unity', () => {
  const { left, right } = panCurves()
  assert.equal(left.length % 2, 1)
  const mid = (left.length - 1) / 2
  assert.equal(left[mid], 1)
  assert.equal(right[mid], 1)
  assert.ok(Math.abs(left[0] - Math.SQRT2) < 1e-6 && Math.abs(right[0]) < 1e-6)
  assert.ok(Math.abs(right[left.length - 1] - Math.SQRT2) < 1e-6)
  // linear interpolation between the curve's points (what the WaveShaper does) stays within 1e-6 of the exact law
  let worst = 0
  for (let k = 0; k < 2000; k++) {
    const p = -1 + (2 * (k + 0.37)) / 2000
    const x = ((p + 1) / 2) * (left.length - 1)
    const i = Math.min(left.length - 2, Math.floor(x)), f = x - i
    const l = left[i] * (1 - f) + left[i + 1] * f
    worst = Math.max(worst, Math.abs(l - panGains(p).l))
  }
  assert.ok(worst < 1e-6, `interpolation error ${worst}`)
})

test('E-02: the reverb impulse is the same in every session and differs between the channels', () => {
  const a = seededReverbData(96000, 2, 0), b = seededReverbData(96000, 2, 0)
  assert.equal(Buffer.compare(Buffer.from(a.buffer), Buffer.from(b.buffer)), 0, 'bit-identical')
  const r = seededReverbData(96000, 2, 1)
  let dot = 0, ea = 0, er = 0
  for (let i = 0; i < a.length; i++) { dot += a[i] * r[i]; ea += a[i] ** 2; er += r[i] ** 2 }
  assert.ok(Math.abs(dot / Math.sqrt(ea * er)) < 0.02, 'channels decorrelated')
  // decays: late energy far below early
  let early = 0, late = 0
  for (let i = 0; i < 9600; i++) early += a[i] ** 2
  for (let i = 86400; i < 96000; i++) late += a[i] ** 2
  assert.ok(late < early * 1e-3)
  const g = mulberry32(1); assert.notEqual(g(), g())
})
