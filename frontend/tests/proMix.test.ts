// Pro mixer state (audio/mixPro/proMix.ts): normalisation of untrusted state, bypass, presets, impulse checks.
import { test } from 'node:test'
import { register } from 'node:module'
import assert from 'node:assert/strict'

// mixerEngine imports without an extension ('../composables/audioPlayback'): add .ts for relative imports that fail.
register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s,c,n){try{return await n(s,c)}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND'||!/^\\.\\.?\\//.test(s))throw e;try{return await n(s+'.ts',c)}catch{return n(s+'/index.ts',c)}}}`))
const M = await import('../src/audio/mixerEngine.ts')
const X = await import('../src/audio/mixPro/proMix.ts')
const U = await import('../src/audio/mixPro/userImpulse.ts')
const D = await import('../src/audio/mixPro/proDsp.ts')

const base = M.defaultChannelSettings
const baseMaster = M.defaultMasterSettings
const norm = (raw: unknown, ids: string[]) => X.normalizeProMix(raw, ids, base, X.sanitizeSettings)

test('a missing, null or non-object state is the default (and a plain project is not "pro active")', () => {
  for (const raw of [undefined, null, 5, 'x', [], {}]) {
    const s = norm(raw, ['a'])
    assert.deepEqual(s, X.defaultProMix())
    assert.equal(X.isProActive(s), false)
  }
  assert.equal(X.isProActive(undefined), false)
})

test('values are clamped, unknown lanes dropped, insert order must be a permutation of the seven stages', () => {
  const s = norm({
    lanes: {
      a: { gate: { enabled: true, threshold: -500, ratio: 999, range: 'x', attack: -3, release: 1e9 }, insertOrder: ['eq', 'eq', 'comp', 'filter', 'bitcrush', 'dist', 'chorus'], bypass: { eq: true, bogus: true, comp: 'yes' } },
      ghost: { gate: { enabled: true } },
    },
  }, ['a', 'b'])
  assert.deepEqual(Object.keys(s.lanes), ['a'])
  const g = s.lanes.a.gate
  assert.equal(g.threshold, -90); assert.equal(g.ratio, 50); assert.equal(g.range, 60); assert.equal(g.attack, 0.05); assert.equal(g.release, 4000)
  assert.deepEqual(s.lanes.a.insertOrder, [...X.DEFAULT_INSERT_ORDER])
  assert.deepEqual(s.lanes.a.bypass, { eq: true })
  const ok = norm({ lanes: { a: { insertOrder: ['comp', 'eq', 'delay', 'chorus', 'dist', 'bitcrush', 'filter'] } } }, ['a'])
  assert.deepEqual(ok.lanes.a.insertOrder, ['comp', 'eq', 'delay', 'chorus', 'dist', 'bitcrush', 'filter'])
  assert.equal(X.isProActive(ok), true)
})

test('buses and sends: only existing buses, no duplicate or lane-colliding ids, at most 8 buses, send levels clamped', () => {
  const raw = {
    buses: [{ id: 'bus1', name: 'Verb' }, { id: 'bus1', name: 'dup' }, { id: 'a', name: 'collides with lane' }, { id: 'master', name: 'x' }, { id: 'bad id!', name: 'x' }, ...Array.from({ length: 12 }, (_, i) => ({ id: `b${i}`, name: `B${i}` }))],
    lanes: { a: { route: 'bus1', sends: [{ busId: 'bus1', level: 9 }, { busId: 'bus1', level: 1 }, { busId: 'nope', level: 1 }] }, b: { route: 'nope' } },
  }
  const s = norm(raw, ['a', 'b'])
  assert.equal(s.buses.length, X.MAX_BUSES)
  assert.deepEqual(s.buses.slice(0, 2).map((b) => b.id), ['bus1', 'b0'])
  assert.equal(s.lanes.a.route, 'bus1')
  assert.deepEqual(s.lanes.a.sends, [{ busId: 'bus1', level: 2 }])
  assert.equal(s.lanes.b.route, 'master')
  assert.equal(s.buses[0].settings.volume, 1)
})

test('sidechain: the source must be another existing lane, and loops are cut', () => {
  const s = norm({ lanes: { a: { sidechain: { enabled: true, sourceLaneId: 'a' } }, b: { sidechain: { enabled: true, sourceLaneId: 'zz' } }, c: { sidechain: { enabled: true, sourceLaneId: 'd' } }, d: { sidechain: { enabled: true, sourceLaneId: 'c' } } } }, ['a', 'b', 'c', 'd'])
  assert.equal(s.lanes.a.sidechain.sourceLaneId, null)
  assert.equal(s.lanes.b.sidechain.sourceLaneId, null)
  const keys = [s.lanes.c.sidechain.sourceLaneId, s.lanes.d.sidechain.sourceLaneId]
  assert.ok(keys.includes(null), 'a c <-> d loop keeps at most one direction')
  assert.ok(!(keys[0] && keys[1]))
  const p = X.dynParamsFor(norm({ lanes: { a: { sidechain: { enabled: true, sourceLaneId: 'b', threshold: -30, ratio: 8 } } } }, ['a', 'b']).lanes.a)
  assert.equal(p.keyExt, 1); assert.equal(p.compOn, 1); assert.equal(p.compThr, -30); assert.equal(p.compRatio, 8); assert.equal(p.gateOn, 0)
  assert.equal(X.dynParamsFor(X.defaultLanePro()).keyExt, 0)
})

test('bypass makes each stage neutral without touching the stored settings', () => {
  const s = base()
  s.eq = { low: 4, mid: 6, high: 3 }; s.comp = { threshold: -30, ratio: 8 }; s.reverb.mix = 0.5
  s.filter = { enabled: true, type: 'lowpass', frequency: 800, resonance: 2 }; s.distortion.enabled = true; s.delay.enabled = true; s.chorus.enabled = true; s.bitcrusher.enabled = true
  const b = X.applyBypass(s, { eq: true, comp: true, reverb: true, filter: true, dist: true, delay: true, chorus: true, bitcrush: true })
  assert.deepEqual(b.eq, { low: 0, mid: 0, high: 0 }); assert.equal(b.comp.ratio, 1); assert.equal(b.reverb.mix, 0)
  assert.equal(b.filter.enabled, false); assert.equal(b.distortion.enabled, false); assert.equal(b.delay.enabled, false); assert.equal(b.chorus.enabled, false); assert.equal(b.bitcrusher.enabled, false)
  assert.equal(s.eq.mid, 6); assert.equal(s.comp.ratio, 8); assert.equal(s.filter.enabled, true)
  assert.equal(X.applyBypass(s, {}), s)
  assert.equal(X.applyBypass(s, undefined), s)
})

test('latency and tail: the limiter adds its look-ahead, an impulse longer than 2 s extends the tail', () => {
  const s = X.defaultProMix()
  assert.equal(X.proLatencyFrames(s, 48000), 0)
  s.master.limiter.enabled = true
  assert.equal(X.proLatencyFrames(s, 48000), D.limiterLatencyFrames(48000))
  assert.equal(D.limiterLatencyFrames(48000), 246)
  assert.equal(D.limiterLatencyFrames(44100), Math.round(0.005 * 44100) + 6)
  s.ir = { name: 'hall', sha256: 'a'.repeat(64), durationSec: 5, channels: 2, sampleRate: 48000 }
  assert.ok(Math.abs(X.proExtraTailSeconds(s, () => 0) - 3) < 1e-9)
})

// ---- presets ----

const lanes = [{ id: 'l1', name: 'Drums', settings: { ...base(), volume: 0.7 } }, { id: 'l2', name: 'Bass', settings: { ...base(), pan: -0.4 } }]
function sampleState(): InstanceType<never> | ReturnType<typeof X.defaultProMix> {
  const s = X.defaultProMix()
  s.lanes.l1 = X.defaultLanePro(); s.lanes.l1.gate.enabled = true; s.lanes.l1.gate.threshold = -42
  s.lanes.l2 = X.defaultLanePro(); s.lanes.l2.sidechain = { enabled: true, sourceLaneId: 'l1', threshold: -28, ratio: 5, knee: 3, attack: 8, release: 140, makeup: 1 }
  s.lanes.l2.insertOrder = ['comp', 'eq', 'delay', 'chorus', 'dist', 'bitcrush', 'filter']
  s.buses.push({ id: 'bus1', name: 'Verb', settings: { ...base(), volume: 0.6 } }); s.lanes.l1.sends = [{ busId: 'bus1', level: 0.3 }]
  s.master.limiter = { enabled: true, ceilingDb: -1.5, releaseMs: 80 }
  return s
}

test('a preset round-trips through text: save, parse, apply gives the saved mixer', () => {
  const master = { ...baseMaster(), volume: 0.9 }
  const preset = X.makePreset('Vocal bus', lanes, master, sampleState() as never, new Date('2026-12-17T10:00:00Z'))
  const parsed = X.parsePreset(JSON.stringify(preset), base, baseMaster, X.sanitizeSettings)
  assert.equal(parsed.name, 'Vocal bus')
  assert.deepEqual(parsed.lanes.map((l) => l.settings.volume), [0.7, 1])
  assert.equal(parsed.master.volume, 0.9)
  const plan = X.planPresetApply(parsed, [{ id: 'l1', name: 'Drums' }, { id: 'l2', name: 'Bass' }], base, X.sanitizeSettings)
  assert.equal(plan.matched, 2); assert.equal(plan.unmatched, 0)
  assert.equal(plan.lanes[0].settings.volume, 0.7); assert.equal(plan.lanes[1].settings.pan, -0.4)
  assert.equal(plan.pro!.lanes.l2.sidechain.sourceLaneId, 'l1'); assert.equal(plan.pro!.lanes.l2.sidechain.threshold, -28)
  assert.equal(plan.pro!.master.limiter.ceilingDb, -1.5); assert.equal(plan.pro!.buses[0].settings.volume, 0.6)
  assert.deepEqual(plan.pro!.lanes.l2.insertOrder, ['comp', 'eq', 'delay', 'chorus', 'dist', 'bitcrush', 'filter'])
})

test('a preset is matched to other lanes by name, then by position, and sidechain sources follow the match', () => {
  const preset = X.makePreset('P', lanes, baseMaster(), sampleState() as never)
  // different ids, same names, order swapped
  const plan = X.planPresetApply(preset, [{ id: 'x2', name: 'Bass' }, { id: 'x1', name: 'Drums' }], base, X.sanitizeSettings)
  assert.deepEqual(plan.lanes.map((l) => [l.id, l.settings.volume, l.settings.pan]), [['x2', 1, -0.4], ['x1', 0.7, 0]])
  assert.equal(plan.pro!.lanes.x2.sidechain.sourceLaneId, 'x1')
  // different names and ids but the same number of lanes: by position
  const pos = X.planPresetApply(preset, [{ id: 'q1', name: 'A' }, { id: 'q2', name: 'B' }], base, X.sanitizeSettings)
  assert.equal(pos.matched, 2)
  // a different number of lanes and no names: nothing is guessed
  const none = X.planPresetApply(preset, [{ id: 'q1', name: 'A' }, { id: 'q2', name: 'B' }, { id: 'q3', name: 'C' }], base, X.sanitizeSettings)
  assert.equal(none.matched, 0); assert.equal(none.unmatched, 3)
})

test('presets from files are refused or clamped, never trusted', () => {
  const bad = (t: string, re: RegExp) => assert.throws(() => X.parsePreset(t, base, baseMaster, X.sanitizeSettings), re)
  bad('not json', /not valid JSON/)
  bad('{"kind":"other"}', /not an L23 mixer preset/)
  bad(JSON.stringify({ kind: 'l23-mix-preset', version: 1, lanes: [], master: {}, name: '   ' }), /no name/)
  bad('x'.repeat(X.MAX_PRESET_BYTES + 1), /too large/)
  const evil = { kind: 'l23-mix-preset', version: 1, name: 'x', lanes: [{ id: 'l1', name: 'n', settings: { volume: 1e9, pan: 'left', eq: { low: -1e9, mid: NaN, high: 99 }, comp: { threshold: 50, ratio: 0 }, filter: { enabled: 'yes', type: 'bandpass', frequency: -5 }, delay: { time: 0, feedback: 5 }, __proto__: { polluted: true } } }], master: { volume: -4 } }
  const p = X.parsePreset(JSON.stringify(evil), base, baseMaster, X.sanitizeSettings)
  const s = p.lanes[0].settings
  assert.equal(s.volume, 2); assert.equal(s.pan, 0); assert.equal(s.eq.low, -24); assert.equal(s.eq.mid, 0); assert.equal(s.eq.high, 24)
  assert.equal(s.comp.threshold, 0); assert.equal(s.comp.ratio, 1); assert.equal(s.filter.enabled, false); assert.equal(s.filter.type, 'lowpass'); assert.equal(s.filter.frequency, 20)
  assert.equal(s.delay.time, 0.01); assert.equal(s.delay.feedback, 0.95)
  assert.equal(p.master.volume, 0)
  assert.equal(({} as Record<string, unknown>).polluted, undefined)
})

test('the preset store keeps, replaces and deletes by name; a damaged entry is skipped, the others stay', () => {
  const mem: Record<string, string> = {}
  const store = { getItem: (k: string) => mem[k] ?? null, setItem: (k: string, v: string) => { mem[k] = v } }
  let list = X.listPresets(store, base, baseMaster, X.sanitizeSettings)
  assert.deepEqual(list, [])
  list = X.savePreset(store, list, X.makePreset('A', lanes, baseMaster(), null))
  list = X.savePreset(store, list, X.makePreset('B', lanes, baseMaster(), null))
  list = X.savePreset(store, list, X.makePreset('A', [lanes[0]], baseMaster(), null))
  assert.deepEqual(list.map((p) => p.name).sort(), ['A', 'B'])
  assert.equal(X.listPresets(store, base, baseMaster, X.sanitizeSettings).find((p) => p.name === 'A')!.lanes.length, 1)
  const stored = JSON.parse(mem[X.PRESET_KEY]); stored.splice(1, 0, { kind: 'nope' }); mem[X.PRESET_KEY] = JSON.stringify(stored)
  assert.equal(X.listPresets(store, base, baseMaster, X.sanitizeSettings).length, 2)
  list = X.deletePreset(store, list, 'A')
  assert.deepEqual(list.map((p) => p.name), ['B'])
  assert.throws(() => X.makePreset('   ', lanes, baseMaster(), null), /needs a name/)
  mem[X.PRESET_KEY] = '{{{'
  assert.deepEqual(X.listPresets(store, base, baseMaster, X.sanitizeSettings), [])
})

// ---- user impulse response checks (the decode itself is measured in the browser) ----

test('impulse checks: sniffing, length, channels, finite samples, silence', () => {
  const bytes = (s: string): Uint8Array => { const b = new Uint8Array(16); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); return b }
  const riff = bytes('RIFF'); riff.set([87, 65, 86, 69], 8)
  assert.equal(U.sniffAudio(riff), 'wav')
  assert.equal(U.sniffAudio(bytes('fLaC')), 'flac')
  assert.equal(U.sniffAudio(bytes('OggS')), 'ogg')
  assert.equal(U.sniffAudio(bytes('ID3')), 'mp3')
  assert.equal(U.sniffAudio(new TextEncoder().encode('hello this is a text file')), null)
  assert.equal(U.sniffAudio(new Uint8Array(4)), null)
  const sr = 48000, ok = new Float32Array(sr / 2); ok[10] = 0.5
  assert.deepEqual(U.checkImpulseData([ok], sr), { peak: 0.5, durationSec: 0.5 })
  const code = (f: () => unknown): string => { try { f(); return 'ACCEPTED' } catch (e) { return (e as { code: string }).code } }
  assert.equal(code(() => U.checkImpulseData([new Float32Array(sr / 2)], sr)), 'silent')
  assert.equal(code(() => U.checkImpulseData([], sr)), 'empty')
  assert.equal(code(() => U.checkImpulseData([ok, ok, ok], sr)), 'channels')
  assert.equal(code(() => U.checkImpulseData([new Float32Array(sr * 11).fill(0.1)], sr)), 'too_long')
  assert.equal(code(() => U.checkImpulseData([new Float32Array(100).fill(0.1)], sr)), 'too_short')
  const nan = new Float32Array(sr / 2); nan[3] = NaN
  assert.equal(code(() => U.checkImpulseData([nan], sr)), 'not_finite')
})

test('bus-path alignment: direct paths are delayed by one compressor look-ahead only while a bus carries something', () => {
  const ids = ['a', 'b']
  const idle = norm({ version: 1, lanes: {}, buses: [{ id: 'bus1', name: 'B', settings: base() }] }, ids)
  assert.equal(X.busesInUse(idle), false)                                  // a bus that exists but carries nothing changes nothing
  assert.equal(X.proLatencyFrames(idle, 44100), 0)
  const routed = norm({ version: 1, lanes: { a: { route: 'bus1' } }, buses: [{ id: 'bus1', name: 'B', settings: base() }] }, ids)
  assert.equal(X.busesInUse(routed), true)
  const sent = norm({ version: 1, lanes: { b: { sends: [{ busId: 'bus1', level: 0.5 }] } }, buses: [{ id: 'bus1', name: 'B', settings: base() }] }, ids)
  assert.equal(X.busesInUse(sent), true)
  assert.equal(X.busPathDelayFrames(44100), 264)                            // measured in the real exported mix (6 ms look-ahead)
  assert.equal(X.busPathDelayFrames(48000), 288)
  assert.equal(X.proLatencyFrames(sent, 48000), 288)
  const both = X.defaultProMix(); both.buses = sent.buses; both.lanes = sent.lanes; both.master.limiter.enabled = true
  assert.equal(X.proLatencyFrames(both, 48000), 288 + D.limiterLatencyFrames(48000))
  assert.equal(X.busesInUse(undefined), false)
})

test('built-in master limiter switch: on by default, off is a pro-active opt-in, junk stays on', () => {
  assert.equal(X.defaultProMix().master.builtInLimiter, true)
  assert.equal(X.isProActive(X.defaultProMix()), false)
  const off = norm({ master: { builtInLimiter: false } }, [])
  assert.equal(off.master.builtInLimiter, false)
  assert.equal(X.isProActive(off), true)
  for (const junk of [undefined, null, 0, 'no', {}]) assert.equal(norm({ master: { builtInLimiter: junk } }, []).master.builtInLimiter, true)
})
