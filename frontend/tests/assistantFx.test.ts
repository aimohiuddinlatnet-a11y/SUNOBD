// DAW-026 / DAW-027 / STU-034 / STU-035: bounded effect design, note lanes and note clips through the assistant's whitelist;
// STU-019 / STU-022: synth patches in lanes and the project's patch library (read-safe, bounded, round trip).
import { test } from 'node:test'
import { register } from 'node:module'
import assert from 'node:assert/strict'

register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s,c,n){try{return await n(s,c)}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND'||!/^\\.\\.?\\//.test(s))throw e;try{return await n(s+'.ts',c)}catch{return n(s+'/index.ts',c)}}}`))
const M = await import('../src/audio/mixerEngine.ts')
const A = await import('../src/audio/mixPro/assistantOps.ts')
const C = await import('../src/audio/mixPro/chatParse.ts')
const X = await import('../src/audio/mixPro/proMix.ts')
const P = await import('../src/audio/mixPro/patternGen.ts')
const IO = await import('../src/audio/synth/synthPatchIO.ts')
const NC = await import('../src/audio/noteClips.ts')
import type { TimelineProject } from '../src/audio/timelineTypes.ts'

let counter = 0
const deps = { newId: () => `id${++counter}`, busBase: M.defaultChannelSettings, sanitize: X.sanitizeSettings, now: () => 1_000_000 }
const lane = (id: string, name: string, extra: Record<string, unknown> = {}) => ({ id, name, clips: [], settings: M.defaultChannelSettings(), ...extra })
const project = (): TimelineProject => ({
  version: 1, pxPerSecond: 40, bpm: 120, snapEnabled: true, master: M.defaultMasterSettings(),
  lanes: [lane('l-vox', 'Lead Vocal'), lane('l-keys', 'Keys', { kind: 'instrument', sound: NC.newLaneSound('instrument') }), lane('l-drums', 'Beat', { kind: 'drums', sound: NC.newLaneSound('drums') })],
}) as unknown as TimelineProject
const ctx = (p: TimelineProject, sel: string | null = null) => ({ project: p, selectedLaneId: sel, selectedClipId: null, newId: () => `n${++counter}` })
const apply = async (p: TimelineProject, ops: unknown[]) => {
  const plan = await A.buildPlan(p, ops, deps)
  const store = new A.PlanStore(); store.add(plan)
  return (await A.confirmPlan(store, plan.id, plan.hash, p, deps)).project
}

test('set_lane_effect: sets only the effect named, clamps through the mixer ranges, gives a wet mix when switched on without one', async () => {
  const p = await apply(project(), [{ op: 'set_lane_effect', lane_id: 'l-vox', effect: 'delay', enabled: true, time: 0.25, feedback: 0.5 }])
  const s = p.lanes[0].settings
  assert.equal(s.delay.enabled, true); assert.equal(s.delay.time, 0.25); assert.equal(s.delay.feedback, 0.5); assert.equal(s.delay.mix, 0.3)
  assert.equal(s.distortion.enabled, false); assert.equal(s.filter.enabled, false)
  const f = await apply(project(), [{ op: 'set_lane_effect', lane_id: 'l-vox', effect: 'filter', enabled: true, filter_type: 'highpass', frequency: 400 }])
  assert.deepEqual([f.lanes[0].settings.filter.type, f.lanes[0].settings.filter.frequency, f.lanes[0].settings.filter.enabled], ['highpass', 400, true])
})

test('set_lane_effect is bounded: unknown effect, out-of-range value, a field the effect has no use for and a path are all refused', async () => {
  const bad = (op: Record<string, unknown>, re: RegExp) => assert.rejects(() => A.buildPlan(project(), [{ op: 'set_lane_effect', lane_id: 'l-vox', enabled: true, ...op }], deps), re)
  await bad({ effect: 'shell' }, /effect must be one of/)
  await bad({ effect: 'delay', time: 9 }, /time must be a number from 0.01 to 1.5/)
  await bad({ effect: 'delay', feedback: 1 }, /feedback must be a number from 0 to 0.9/)
  await bad({ effect: 'bitcrusher', bits: 0 }, /bits must be/)
  await bad({ effect: 'delay', bits: 8 }, /delay does not take bits/)
  await bad({ effect: 'filter', filter_type: 'C:\\x.wav' }, /filter_type must be one of/)
  await bad({ effect: 'delay', code: 'fetch()' }, /does not accept code/)
})

test('add_lane and add_note_clip: a note lane with a generated clip, one undo step (the plan applies on a copy), kind and pattern must match', async () => {
  const p0 = project()
  const p = await apply(p0, [{ op: 'add_lane', lane_id: 'l-new', name: 'Pad', kind: 'instrument' },
    { op: 'add_note_clip', lane_id: 'l-new', new_clip_id: 'c-new', timeline_start: 2, bars: 4, pattern: 'chords', root: 57, mode: 'minor' }])
  assert.equal(p0.lanes.length, 3, 'the project given is not touched'); assert.equal(p.lanes.length, 4)
  const l = p.lanes[3], c = l.clips[0]
  assert.equal(l.kind, 'instrument'); assert.ok(l.sound)
  assert.equal(c.type, 'midi'); assert.equal(c.timelineStart, 2); assert.equal(c.bars, 4); assert.equal(c.trimEnd, 8)
  assert.equal(c.notes!.length, 12) // 4 bars x a triad
  assert.deepEqual(c.notes!.slice(0, 3).map((n) => n.note), [57, 60, 64]) // A minor triad
  await assert.rejects(() => A.buildPlan(p0, [{ op: 'add_note_clip', lane_id: 'l-keys', new_clip_id: 'x', timeline_start: 0, bars: 2, pattern: 'drums_basic' }], deps), /needs a drum lane/)
  await assert.rejects(() => A.buildPlan(p0, [{ op: 'add_note_clip', lane_id: 'l-vox', new_clip_id: 'x', timeline_start: 0, bars: 2, pattern: 'chords' }], deps), /audio lane/)
  await assert.rejects(() => A.buildPlan(p0, [{ op: 'add_lane', lane_id: 'l-keys', name: 'x', kind: 'drums' }], deps), /already used/)
  await assert.rejects(() => A.buildPlan(p0, [{ op: 'add_note_clip', lane_id: 'l-keys', new_clip_id: 'x', timeline_start: 0, bars: 99, pattern: 'bass' }], deps), /bars must be/)
})

test('patterns: deterministic, in range, one chord per bar, drum notes on the General MIDI pads the kit maps', () => {
  const a = P.generatePattern('arpeggio', 60, 'major', 2, 120), b = P.generatePattern('arpeggio', 60, 'major', 2, 120)
  assert.deepEqual(a, b); assert.equal(a.length, 32)
  assert.ok(a.every((n) => n.note >= 0 && n.note <= 127 && n.durationSec > 0 && n.startSec >= 0 && n.startSec < 4))
  const d = P.generatePattern('drums_four', 60, 'major', 1, 120)
  assert.deepEqual(d.filter((n) => n.note === 36).map((n) => n.startSec), [0, 0.5, 1, 1.5])
  assert.ok(d.every((n) => [36, 39, 42].includes(n.note) && n.channel === 9))
  const ch = P.generatePattern('chords', 60, 'major', 4, 100)
  assert.equal(new Set(ch.map((n) => n.startSec)).size, 4)
})

test('chat grammar: effects, note lanes and clips, repeating a clip - each becomes whitelisted ops that validate', async () => {
  const p = project()
  const eff = C.parseChat('make Lead Vocal sound like a telephone', ctx(p))
  assert.deepEqual(eff.problems, []); assert.deepEqual(eff.ops.map((o) => o.op), ['set_lane_effect', 'set_lane_effect'])
  const dl = C.parseChat('add a delay of 250 ms with feedback 40% and mix 35% on Lead Vocal', ctx(p))
  assert.deepEqual(dl.ops[0], { op: 'set_lane_effect', lane_id: 'l-vox', effect: 'delay', enabled: true, time: 0.25, feedback: 0.4, mix: 0.35 })
  const lp = C.parseChat('lowpass at 1.5 khz on Lead Vocal', ctx(p))
  assert.deepEqual(lp.ops[0], { op: 'set_lane_effect', lane_id: 'l-vox', effect: 'filter', enabled: true, filter_type: 'lowpass', frequency: 1500 })
  const lane = C.parseChat('add a drum lane called Groove', ctx(p))
  assert.equal(lane.ops[0].op, 'add_lane'); assert.equal(lane.ops[0].kind, 'drums'); assert.equal(lane.ops[0].name, 'Groove')
  const chords = C.parseChat('add chords on Keys for 8 bars in A minor', ctx(p))
  assert.deepEqual(chords.ops.map((o) => o.op), ['add_note_clip'])
  assert.equal(chords.ops[0].lane_id, 'l-keys'); assert.equal(chords.ops[0].bars, 8); assert.equal(chords.ops[0].root, 69); assert.equal(chords.ops[0].mode, 'minor')
  const beat = C.parseChat('add a drum beat for 2 bars at bar 3', ctx(p))
  assert.equal(beat.ops[0].lane_id, 'l-drums'); assert.equal(beat.ops[0].timeline_start, 4); assert.equal(beat.ops[0].pattern, 'drums_basic')
  const newLane = C.parseChat('write a bassline for 4 bars', ctx(project().lanes.length ? { ...project(), lanes: [lane0()] } as TimelineProject : p))
  assert.deepEqual(newLane.ops.map((o) => o.op), ['add_lane', 'add_note_clip'])
  for (const r of [eff, dl, lp, lane, chords, beat]) A.validateOps(r.ops)
  const after = await apply(p, chords.ops)
  assert.equal(after.lanes[1].clips.length, 1)
  function lane0() { return lane_('l-a', 'Audio') }
  function lane_(id: string, name: string) { return { id, name, clips: [], settings: M.defaultChannelSettings() } }
  // the repeat grammar: N duplicates one clip length apart
  const withClip = await apply(p, chords.ops)
  const rep = C.parseChat('repeat the clip on Keys 3 times', ctx(withClip))
  assert.deepEqual(rep.ops.map((o) => o.op), ['duplicate_clip', 'duplicate_clip', 'duplicate_clip'])
  assert.deepEqual(rep.ops.map((o) => o.timeline_start), [16, 32, 48])
})

test('synth patches: a damaged or hostile patch is made safe, a lane keeps its wavetable patch through readLaneSound, the library is bounded and replaces by name', () => {
  assert.equal(IO.readPatch('x'), null); assert.equal(IO.readPatch([]), null)
  const p = IO.readPatch({ name: '  <b>x</b>\u0000'.repeat(10), master: 9, osc: [{ wave: 'evil', level: -3, unison: 99, detune: 1e9 }], filter: { cutoff: 1, type: 'nope' }, poly: { voices: 500 },
    mod: [{ src: 'lfo1', dst: 'cutoff', amount: 100 }, { src: 'shell', dst: 'cutoff', amount: 1 }, ...Array.from({ length: 20 }, () => ({ src: 'lfo2', dst: 'pitch', amount: 0.1 }))] })!
  assert.equal(p.master, 1); assert.equal(p.osc[0].wave, 'saw'); assert.equal(p.osc[0].level, 0); assert.equal(p.osc[0].unison, 8); assert.equal(p.osc[0].detune, 100)
  assert.equal(p.filter.cutoff, 20); assert.equal(p.filter.type, 'lp'); assert.equal(p.poly.voices, 16); assert.equal(p.mod.length, 8); assert.equal(p.mod[0].amount, 4)
  assert.ok(p.name.length <= IO.PATCH_NAME_MAX)
  const ls = NC.readLaneSound({ sound: { type: 'synth', preset: 'piano' }, wt: { name: 'Wob', osc: [{ wave: 'square' }], mod: [{ src: 'lfo1', dst: 'cutoff', amount: 2 }] } }, 'instrument')
  assert.equal(ls.wt!.name, 'Wob'); assert.equal(ls.wt!.mod[0].dst, 'cutoff'); assert.equal(ls.wt!.osc[0].wave, 'square')
  assert.equal(NC.readLaneSound({ wt: { name: 'x' } }, 'drums').wt, undefined, 'a drum lane has no synth patch')
  assert.equal(NC.readLaneSound({ wt: 'junk' }, 'instrument').wt, undefined)
  let lib: ReturnType<typeof IO.savePatch> = []
  lib = IO.savePatch(lib, 'A', IO.fullPatch({})); lib = IO.savePatch(lib, 'B', IO.fullPatch({ master: 0.2 })); lib = IO.savePatch(lib, 'A', IO.fullPatch({ master: 0.9 }))
  assert.deepEqual(lib.map((x) => [x.name, x.master]), [['A', 0.9], ['B', 0.2]])
  assert.deepEqual(IO.deletePatch(lib, 'A').map((x) => x.name), ['B'])
  for (let i = 0; lib.length < IO.MAX_USER_PATCHES; i++) lib = IO.savePatch(lib, `p${i}`, IO.fullPatch({}))
  assert.throws(() => IO.savePatch(lib, 'one too many', IO.fullPatch({})), /at most/)
  assert.deepEqual(IO.readPatchLibrary(JSON.parse(JSON.stringify(lib))), lib)
})

// ---- generate_clip (DAW-027 / STU-035): plan / confirm / hash / stale / bounded validation. The GPU queue and the
// placement of the take are tested in tests/components/assistantGenerate.spec.ts. Deterministic scripted ops, not a live model. ----
const gen = (extra: Record<string, unknown> = {}) => ({ op: 'generate_clip', lane_id: 'l-vox', new_clip_id: 'gen1', timeline_start: 4, prompt: 'warm lo-fi piano loop, 80 bpm', duration: 20, ...extra })

test('generate_clip: a plan is built (dry run), shows its prompt, does not change the project and Confirm returns the same project', async () => {
  const p = project()
  const before = JSON.stringify(p)
  const plan = await A.buildPlan(p, [gen()], deps)
  assert.equal(plan.lines[0].op, 'generate_clip'); assert.equal(plan.lines[0].params.prompt, 'warm lo-fi piano loop, 80 bpm'); assert.equal(plan.lines[0].params.lane, 'Lead Vocal')
  assert.equal(JSON.stringify(p), before)
  const store = new A.PlanStore(); store.add(plan)
  const { project: next, plan: done } = await A.confirmPlan(store, plan.id, plan.hash, p, deps)
  assert.equal(done.state, 'applied'); assert.equal(done.afterRevision, done.revision, 'the project itself is not changed by Confirm; the queued job places the clip later')
  assert.equal(JSON.stringify(next), before)
  await assert.rejects(() => A.confirmPlan(store, plan.id, plan.hash, p, deps), /already applied/)
})

test('generate_clip: a wrong hash or a moved project is refused', async () => {
  const p = project()
  const plan = await A.buildPlan(p, [gen()], deps)
  const store = new A.PlanStore(); store.add(plan)
  await assert.rejects(() => A.confirmPlan(store, plan.id, 'f'.repeat(64), p, deps), { code: 'HASH_MISMATCH' })
  const moved = project(); moved.bpm = 99
  await assert.rejects(() => A.confirmPlan(store, plan.id, plan.hash, moved, deps), { code: 'STALE_REVISION' })
})

test('generate_clip is bounded: note lane, frozen lane, missing lane, used clip id, two generations in one plan, bad prompt / duration / extra field (a source) are refused', async () => {
  const bad = async (ops: unknown[], p = project()) => assert.rejects(() => A.buildPlan(p, ops, deps), (e: { code?: string }) => ['INVALID_OP', 'UNSUPPORTED', 'NOT_FOUND', 'CONFLICT', 'LIMIT'].includes(e.code ?? ''))
  await bad([gen({ lane_id: 'l-keys' })]); await bad([gen({ lane_id: 'l-drums' })]); await bad([gen({ lane_id: 'nope' })])
  const frozen = project(); (frozen.lanes[0] as { frozen?: boolean }).frozen = true; await bad([gen()], frozen)
  const used = project(); used.lanes[0].clips.push({ id: 'gen1', sourceLabel: 'x', timelineStart: 0, trimStart: 0, trimEnd: 1 } as never); await bad([gen()], used)
  await bad([gen(), gen({ new_clip_id: 'gen2' })])
  await bad([gen({ prompt: '' })]); await bad([gen({ prompt: 'x'.repeat(401) })]); await bad([gen({ prompt: 'use C:\\Users\\me\\song.wav' })]); await bad([gen({ prompt: 'see https://x.test/a.wav' })])
  await bad([gen({ duration: 4 })]); await bad([gen({ duration: 61 })]); await bad([gen({ duration: '20' })])
  await bad([gen({ source_track_id: 12 })]); await bad([gen({ audio_url: '/api/x.wav' })]); await bad([gen({ reference_path: 'C:/a.wav' })])
  assert.throws(() => A.validateOps([{ op: 'generate_clip', lane_id: 'l-vox' }]), /needs new_clip_id/)
})

test('generate_clip prompt is normalised (control characters and runs of spaces) and the whitelist copy still equals the editor whitelist', async () => {
  const [o] = A.validateOps([gen({ prompt: '  slow\u0007   pads \n  in D  ' })])
  assert.equal(o.prompt, 'slow pads in D')
  const fs = await import('node:fs')
  const file = JSON.parse(fs.readFileSync(new URL('../../backend/app/assistant_ops_spec.json', import.meta.url), 'utf8'))
  assert.ok(file.ops.generate_clip); assert.deepEqual(file, JSON.parse(JSON.stringify(A.opsSpec())))
})
