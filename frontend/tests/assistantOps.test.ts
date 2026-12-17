// In-app assistant (audio/mixPro/assistantOps.ts + chatParse.ts): bounded operations, plan -> confirm -> apply, undo checks.
import { test } from 'node:test'
import { register } from 'node:module'
import assert from 'node:assert/strict'

register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s,c,n){try{return await n(s,c)}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND'||!/^\\.\\.?\\//.test(s))throw e;try{return await n(s+'.ts',c)}catch{return n(s+'/index.ts',c)}}}`))
const M = await import('../src/audio/mixerEngine.ts')
const A = await import('../src/audio/mixPro/assistantOps.ts')
const C = await import('../src/audio/mixPro/chatParse.ts')
const X = await import('../src/audio/mixPro/proMix.ts')
import type { TimelineProject } from '../src/audio/timelineTypes.ts'

let counter = 0
let clock = 1_000_000
const deps = { newId: () => `id${++counter}`, busBase: M.defaultChannelSettings, sanitize: X.sanitizeSettings, now: () => clock }

function project(): TimelineProject {
  const lane = (id: string, name: string, clips: unknown[]) => ({ id, name, clips, settings: M.defaultChannelSettings() })
  return {
    version: 1, pxPerSecond: 40, bpm: 120, snapEnabled: true, master: M.defaultMasterSettings(),
    lanes: [
      lane('l-drums', 'Drums', [{ id: 'c1', sourceLabel: 'kick loop', sourceUrl: 'u1', timelineStart: 0, trimStart: 0, trimEnd: 8, fadeInDuration: 0.1, fadeOutDuration: 0.2 }, { id: 'c2', sourceLabel: 'fill', sourceUrl: 'u2', timelineStart: 10, trimStart: 1, trimEnd: 3 }]),
      lane('l-bass', 'Bass', [{ id: 'c3', sourceLabel: 'bassline', sourceUrl: 'u3', timelineStart: 2, trimStart: 0, trimEnd: 6 }]),
      lane('l-vox', 'Lead Vocal', []),
    ],
  } as unknown as TimelineProject
}
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T
const ctx = (p: TimelineProject, sel: Partial<{ lane: string; clip: string }> = {}) => ({ project: p, selectedLaneId: sel.lane ?? null, selectedClipId: sel.clip ?? null, newId: () => `n${++counter}` })

test('validateOps: only whitelisted operations with exactly their fields, each value in range', () => {
  const bad = (ops: unknown, re: RegExp) => assert.throws(() => A.validateOps(ops), re)
  bad([], /1 to 25/)
  bad('x', /1 to 25/)
  bad(Array.from({ length: 26 }, () => ({ op: 'set_tempo', bpm: 100 })), /1 to 25/)
  bad([{ op: 'run_shell', cmd: 'del' }], /not supported/)
  bad([{ op: 'set_tempo', bpm: 100, extra: 1 }], /does not accept extra/)
  bad([{ op: 'set_tempo' }], /needs bpm/)
  bad([{ op: 'set_tempo', bpm: 1000 }], /bpm must be a number from 30 to 300/)
  bad([{ op: 'set_tempo', bpm: '120' }], /bpm must be a number/)
  bad([{ op: 'set_lane_gain', lane_id: 'a', gain: 5 }], /gain must be/)
  bad([{ op: 'set_lane_gain', lane_id: 'a/../b', gain: 1 }], /lane_id must be an id/)
  bad([{ op: 'rename_lane', lane_id: 'a', name: 'C:\\Windows\\system32' }], /path or URL/)
  bad([{ op: 'rename_lane', lane_id: 'a', name: 'https://evil.example/x' }], /path or URL/)
  bad([{ op: 'rename_lane', lane_id: 'a', name: '   ' }], /1 to 60/)
  bad([{ op: 'set_lane_bypass', lane_id: 'a', stage: 'exec', bypassed: true }], /stage must be one of/)
  bad([{ op: 'set_insert_order', lane_id: 'a', order: ['eq', 'eq'] }], /each of/)
  bad([null], /object with an "op"/)
  bad([{ op: 'constructor' }], /not supported/)
  bad([{ op: '__proto__' }], /not supported/)
  const good = A.validateOps([{ op: 'set_lane_gate', lane_id: 'a', enabled: true, threshold: -40 }, { op: 'set_lane_sidechain', lane_id: 'a', enabled: true, source_lane_id: null }])
  assert.equal(good.length, 2)
})

test('plan: a dry run on a copy (the project is not touched), a hash bound to the revision and the operations', async () => {
  const p = project(), before = clone(p)
  const plan = await A.buildPlan(p, [{ op: 'set_lane_muted', lane_id: 'l-drums', muted: true }, { op: 'set_tempo', bpm: 90 }], deps)
  assert.deepEqual(p, before)
  assert.equal(plan.state, 'pending'); assert.equal(plan.lines.length, 2)
  assert.deepEqual(plan.lines[0], { op: 'set_lane_muted', params: { lane_id: 'l-drums', muted: true, lane: 'Drums' } })
  assert.match(plan.hash, /^[0-9a-f]{64}$/)
  assert.equal(plan.hash, await A.planHash(plan.revision, plan.ops))
  const again = await A.buildPlan(p, plan.ops, deps)
  assert.equal(again.hash, plan.hash, 'same project, same ops, same hash')
  const other = await A.buildPlan(p, [{ op: 'set_tempo', bpm: 91 }], deps)
  assert.notEqual(other.hash, plan.hash)
  // an impossible plan is refused at planning time, not at confirmation
  await assert.rejects(A.buildPlan(p, [{ op: 'set_lane_muted', lane_id: 'nope', muted: true }], deps), /does not exist/)
  await assert.rejects(A.buildPlan(p, [{ op: 'split_clip', lane_id: 'l-drums', clip_id: 'c1', at: 99, new_clip_id: 'x' }], deps), /inside the clip/)
  await assert.rejects(A.buildPlan(p, [{ op: 'split_clip', lane_id: 'l-drums', clip_id: 'c1', at: 4, new_clip_id: 'c2' }], deps), /already used/)
})

test('confirm: applies once, with the exact hash, on the revision it was made on; every other case refuses and changes nothing', async () => {
  const p = project()
  const store = new A.PlanStore()
  const mk = async (ops: unknown[]) => { const pl = await A.buildPlan(p, ops, deps); store.add(pl); return pl }
  const plan = await mk([{ op: 'set_lane_gain', lane_id: 'l-bass', gain: 0.5 }])
  const snapshot = clone(p)
  const refuse = async (id: string, hash: string, proj: TimelineProject, code: string) => {
    await assert.rejects(A.confirmPlan(store, id, hash, proj, deps), (e: { code: string }) => e.code === code, code)
  }
  await refuse(plan.id, 'f'.repeat(64), p, 'HASH_MISMATCH')
  await refuse(plan.id, '', p, 'HASH_MISMATCH')
  await refuse(plan.id, plan.hash.toUpperCase(), p, 'HASH_MISMATCH')
  await refuse('plan_unknown', plan.hash, p, 'NOT_FOUND')
  const moved = clone(p); moved.bpm = 100
  await refuse(plan.id, plan.hash, moved, 'STALE_REVISION')
  const tampered = clone(plan); tampered.ops[0].gain = 2; store.add({ ...tampered, id: 'plan_tampered' })
  await refuse('plan_tampered', plan.hash, p, 'HASH_MISMATCH')
  assert.deepEqual(p, snapshot)
  assert.equal(plan.state, 'pending')
  const done = await A.confirmPlan(store, plan.id, plan.hash, p, deps)
  assert.equal(done.project.lanes[1].settings.volume, 0.5)
  assert.equal(p.lanes[1].settings.volume, 1, 'the input project is not mutated')
  assert.equal(plan.state, 'applied')
  await refuse(plan.id, plan.hash, done.project, 'USED')
  // cancelled and expired plans
  const c = await mk([{ op: 'set_tempo', bpm: 80 }]); A.cancelPlan(store, c.id)
  await refuse(c.id, c.hash, p, 'USED')
  const e = await mk([{ op: 'set_tempo', bpm: 81 }]); clock += A.PLAN_TTL_MS + 1
  await refuse(e.id, e.hash, p, 'EXPIRED')
  clock = 1_000_000
})

test('undo check: a plan can be undone only while the project is exactly what the plan left', async () => {
  const p = project(), store = new A.PlanStore()
  const plan = await A.buildPlan(p, [{ op: 'set_lane_pan', lane_id: 'l-drums', pan: -0.5 }], deps); store.add(plan)
  assert.equal(await A.canUndoPlan(plan, p), false, 'not applied yet')
  const { project: after } = await A.confirmPlan(store, plan.id, plan.hash, p, deps)
  assert.equal(await A.canUndoPlan(plan, after), true)
  const edited = clone(after); edited.lanes[0].settings.volume = 0.3
  assert.equal(await A.canUndoPlan(plan, edited), false, 'edited since')
  assert.equal(await A.canUndoPlan(plan, p), false, 'already back')
  const zoomOnly = { ...clone(after), pxPerSecond: 200 }
  assert.equal(await A.canUndoPlan(plan, zoomOnly), true, 'zoom is view state, not an edit')
})

async function run(ops: unknown[], p = project()): Promise<TimelineProject> {
  const store = new A.PlanStore(), plan = await A.buildPlan(p, ops, deps); store.add(plan)
  return (await A.confirmPlan(store, plan.id, plan.hash, p, deps)).project
}

test('timeline operations: move, trim, fades, mute (lane and clip), gain, pan, tempo, loop, split, duplicate, remove, rename', async () => {
  let r = await run([{ op: 'move_clip', lane_id: 'l-drums', clip_id: 'c2', timeline_start: 16.5 }])
  assert.equal(r.lanes[0].clips[1].timelineStart, 16.5)
  r = await run([{ op: 'trim_clip', lane_id: 'l-drums', clip_id: 'c1', trim_start: 1, trim_end: 5 }])
  assert.deepEqual([r.lanes[0].clips[0].trimStart, r.lanes[0].clips[0].trimEnd], [1, 5])
  await assert.rejects(run([{ op: 'trim_clip', lane_id: 'l-drums', clip_id: 'c1', trim_start: 5, trim_end: 5 }]), /greater than/)
  r = await run([{ op: 'set_clip_fades', lane_id: 'l-drums', clip_id: 'c1', fade_in: 0.5, fade_out: 1.5 }])
  assert.deepEqual([r.lanes[0].clips[0].fadeInDuration, r.lanes[0].clips[0].fadeOutDuration], [0.5, 1.5])
  r = await run([{ op: 'set_lane_muted', lane_id: 'l-bass', muted: true }, { op: 'set_clip_muted', lane_id: 'l-drums', clip_id: 'c1', muted: true }])
  assert.equal(r.lanes[1].settings.muted, true); assert.equal(r.lanes[0].clips[0].muted, true)
  r = await run([{ op: 'set_lane_gain', lane_id: 'l-vox', gain: 1.25 }, { op: 'set_lane_pan', lane_id: 'l-vox', pan: 0.3 }, { op: 'set_tempo', bpm: 93.5 }])
  assert.deepEqual([r.lanes[2].settings.volume, r.lanes[2].settings.pan, r.bpm], [1.25, 0.3, 93.5])
  r = await run([{ op: 'set_loop_region', enabled: true, start: 4, end: 12 }])
  assert.deepEqual(r.loopRegion, { start: 4, end: 12, enabled: true })
  await assert.rejects(run([{ op: 'set_loop_region', enabled: true, start: 4, end: 4 }]), /after its start/)
  // split: clip c1 spans 0..8 s; at 3 s the source is cut at 3, the pieces meet, the cut fades are removed
  r = await run([{ op: 'split_clip', lane_id: 'l-drums', clip_id: 'c1', at: 3, new_clip_id: 'c1b' }])
  const [left, right] = r.lanes[0].clips
  assert.deepEqual([left.id, left.trimEnd, left.fadeOutDuration, right.id, right.timelineStart, right.trimStart, right.trimEnd, right.fadeInDuration], ['c1', 3, 0, 'c1b', 3, 3, 8, 0])
  assert.equal(r.lanes[0].clips.length, 3)
  // a warped clip is split in source seconds by its stretch factor
  const w = project(); Object.assign(w.lanes[0].clips[0], { warpEnabled: true, originalBpm: 60 }); w.bpm = 120
  r = await run([{ op: 'split_clip', lane_id: 'l-drums', clip_id: 'c1', at: 2, new_clip_id: 'cw' }], w)
  assert.equal(r.lanes[0].clips[0].trimEnd, 4, 'stretch 0.5: 2 timeline seconds = 4 source seconds')
  r = await run([{ op: 'duplicate_clip', lane_id: 'l-bass', clip_id: 'c3', timeline_start: 20, new_clip_id: 'c3copy' }])
  assert.deepEqual(r.lanes[1].clips.map((c) => [c.id, c.timelineStart]), [['c3', 2], ['c3copy', 20]])
  r = await run([{ op: 'remove_clip', lane_id: 'l-drums', clip_id: 'c2' }, { op: 'rename_lane', lane_id: 'l-vox', name: 'Vox 1' }])
  assert.deepEqual(r.lanes[0].clips.map((c) => c.id), ['c1']); assert.equal(r.lanes[2].name, 'Vox 1')
  // a note clip cannot be split by the assistant
  const n = project(); Object.assign(n.lanes[1].clips[0], { type: 'midi', notes: [] })
  await assert.rejects(run([{ op: 'split_clip', lane_id: 'l-bass', clip_id: 'c3', at: 4, new_clip_id: 'zz' }], n), /note clips/)
  assert.equal(r.proMix, undefined, 'timeline-only plans leave no pro mixer state behind')
})

test('mixer operations: eq, comp, reverb, gate, sidechain (with its loop refusal), bypass, insert order, buses, sends, routing, master limiter', async () => {
  let r = await run([{ op: 'set_lane_eq', lane_id: 'l-bass', low: 3, high: -2 }, { op: 'set_lane_comp', lane_id: 'l-bass', threshold: -18, ratio: 3 }, { op: 'set_lane_reverb', lane_id: 'l-bass', mix: 0.25 }])
  assert.deepEqual(r.lanes[1].settings.eq, { low: 3, mid: 0, high: -2 }); assert.deepEqual(r.lanes[1].settings.comp, { threshold: -18, ratio: 3 }); assert.equal(r.lanes[1].settings.reverb.mix, 0.25)
  r = await run([{ op: 'set_lane_gate', lane_id: 'l-vox', enabled: true, threshold: -45, ratio: 6 }])
  assert.deepEqual([r.proMix!.lanes['l-vox'].gate.enabled, r.proMix!.lanes['l-vox'].gate.threshold, r.proMix!.lanes['l-vox'].gate.ratio], [true, -45, 6])
  r = await run([{ op: 'set_lane_sidechain', lane_id: 'l-bass', enabled: true, source_lane_id: 'l-drums', threshold: -30, ratio: 6 }])
  assert.equal(r.proMix!.lanes['l-bass'].sidechain.sourceLaneId, 'l-drums'); assert.equal(r.proMix!.lanes['l-bass'].sidechain.ratio, 6)
  await assert.rejects(run([{ op: 'set_lane_sidechain', lane_id: 'l-bass', enabled: true, source_lane_id: 'l-bass' }]), /own sidechain source/)
  await assert.rejects(run([{ op: 'set_lane_sidechain', lane_id: 'l-bass', enabled: true, source_lane_id: 'ghost' }]), /does not exist/)
  await assert.rejects(run([{ op: 'set_lane_sidechain', lane_id: 'l-bass', enabled: true, source_lane_id: 'l-drums' }, { op: 'set_lane_sidechain', lane_id: 'l-drums', enabled: true, source_lane_id: 'l-bass' }]), /sidechain loop/)
  r = await run([{ op: 'set_lane_bypass', lane_id: 'l-bass', stage: 'eq', bypassed: true }, { op: 'set_lane_bypass', lane_id: 'l-bass', stage: 'reverb', bypassed: true }, { op: 'set_lane_bypass', lane_id: 'l-bass', stage: 'reverb', bypassed: false }])
  assert.deepEqual(r.proMix!.lanes['l-bass'].bypass, { eq: true })
  r = await run([{ op: 'set_insert_order', lane_id: 'l-bass', order: ['comp', 'eq', 'delay', 'chorus', 'dist', 'bitcrush', 'filter'] }])
  assert.deepEqual(r.proMix!.lanes['l-bass'].insertOrder, ['comp', 'eq', 'delay', 'chorus', 'dist', 'bitcrush', 'filter'])
  r = await run([
    { op: 'add_bus', bus_id: 'bus1', name: 'Drum group' }, { op: 'set_bus_volume', bus_id: 'bus1', gain: 0.7 }, { op: 'set_lane_route', lane_id: 'l-drums', route: 'bus1' },
    { op: 'add_bus', bus_id: 'bus2', name: 'Verb' }, { op: 'set_lane_send', lane_id: 'l-vox', bus_id: 'bus2', level: 0.4 }, { op: 'set_bus_muted', bus_id: 'bus2', muted: true },
    { op: 'set_master_limiter', enabled: true, ceiling_db: -1.5, release_ms: 150 },
  ])
  const s = r.proMix!
  assert.deepEqual(s.buses.map((b) => [b.id, b.name, b.settings.volume, b.settings.muted]), [['bus1', 'Drum group', 0.7, false], ['bus2', 'Verb', 1, true]])
  assert.equal(s.lanes['l-drums'].route, 'bus1'); assert.deepEqual(s.lanes['l-vox'].sends, [{ busId: 'bus2', level: 0.4 }])
  assert.deepEqual(s.master.limiter, { enabled: true, ceilingDb: -1.5, releaseMs: 150 })
  assert.equal(X.isProActive(s), true)
  // send level 0 removes the send; unknown bus / duplicate ids are refused
  r = await run([{ op: 'add_bus', bus_id: 'bus1', name: 'B' }, { op: 'set_lane_send', lane_id: 'l-vox', bus_id: 'bus1', level: 0.5 }, { op: 'set_lane_send', lane_id: 'l-vox', bus_id: 'bus1', level: 0 }])
  assert.deepEqual(r.proMix!.lanes['l-vox'].sends, [])
  await assert.rejects(run([{ op: 'set_lane_send', lane_id: 'l-vox', bus_id: 'nobus', level: 0.5 }]), /bus "nobus" does not exist/)
  await assert.rejects(run([{ op: 'add_bus', bus_id: 'l-vox', name: 'x' }]), /already used/)
  await assert.rejects(run([{ op: 'set_lane_route', lane_id: 'l-vox', route: 'nobus' }]), /does not exist/)
})

// ---- chat grammar ----

const parse = (text: string, p = project(), sel: Partial<{ lane: string; clip: string }> = {}) => C.parseChat(text, ctx(p, sel))
const ops = (text: string, p?: TimelineProject, sel?: Partial<{ lane: string; clip: string }>) => { const r = parse(text, p, sel); assert.deepEqual(r.problems, [], text); return r.ops }

test('chat grammar: timeline requests become the exact operations', () => {
  assert.deepEqual(ops('mute the drums'), [{ op: 'set_lane_muted', lane_id: 'l-drums', muted: true }])
  assert.deepEqual(ops('Unmute Bass'), [{ op: 'set_lane_muted', lane_id: 'l-bass', muted: false }])
  assert.deepEqual(ops('set drums volume to 50%'), [{ op: 'set_lane_gain', lane_id: 'l-drums', gain: 0.5 }])
  assert.deepEqual(ops('set bass gain to -6 dB'), [{ op: 'set_lane_gain', lane_id: 'l-bass', gain: 0.5012 }])
  assert.deepEqual(ops('turn the bass down by 6 dB'), [{ op: 'set_lane_gain', lane_id: 'l-bass', gain: 0.5012 }])
  assert.deepEqual(ops('pan the lead vocal left 30%'), [{ op: 'set_lane_pan', lane_id: 'l-vox', pan: -0.3 }])
  assert.deepEqual(ops('pan bass right'), [{ op: 'set_lane_pan', lane_id: 'l-bass', pan: 1 }])
  assert.deepEqual(ops('pan drums to the centre'), [{ op: 'set_lane_pan', lane_id: 'l-drums', pan: 0 }])
  assert.deepEqual(ops('set the tempo to 96'), [{ op: 'set_tempo', bpm: 96 }])
  assert.deepEqual(ops('change to 140 bpm'), [{ op: 'set_tempo', bpm: 140 }])
  assert.deepEqual(ops('loop from 4 s to 12 s'), [{ op: 'set_loop_region', enabled: true, start: 4, end: 12 }])
  assert.deepEqual(ops('loop from bar 2 to bar 4'), [{ op: 'set_loop_region', enabled: true, start: 2, end: 6 }])
  assert.deepEqual(ops('fade in clip 1 on drums for 2 seconds'), [{ op: 'set_clip_fades', lane_id: 'l-drums', clip_id: 'c1', fade_in: 2, fade_out: 0.2 }])
  assert.deepEqual(ops('fade out the bassline over 500 ms', project(), { lane: 'l-bass' }), [{ op: 'set_clip_fades', lane_id: 'l-bass', clip_id: 'c3', fade_in: 0, fade_out: 0.5 }])
  assert.deepEqual(ops('move clip 2 on drums to 20 s'), [{ op: 'move_clip', lane_id: 'l-drums', clip_id: 'c2', timeline_start: 20 }])
  assert.deepEqual(ops('trim clip 1 on drums from 1 s to 5 s'), [{ op: 'trim_clip', lane_id: 'l-drums', clip_id: 'c1', trim_start: 1, trim_end: 5 }])
  const sp = ops('split clip 1 on drums at 3 s'); assert.equal(sp[0].op, 'split_clip'); assert.equal(sp[0].at, 3); assert.match(String(sp[0].new_clip_id), /^n\d+$/)
  const du = ops('duplicate the bass clip'); assert.equal(du[0].op, 'duplicate_clip'); assert.equal(du[0].timeline_start, 8)
  assert.deepEqual(ops('delete clip 2 on drums'), [{ op: 'remove_clip', lane_id: 'l-drums', clip_id: 'c2' }])
  assert.deepEqual(ops('mute clip 2 on drums'), [{ op: 'set_clip_muted', lane_id: 'l-drums', clip_id: 'c2', muted: true }])
  assert.deepEqual(ops('mute drums; set tempo to 100'), [{ op: 'set_lane_muted', lane_id: 'l-drums', muted: true }, { op: 'set_tempo', bpm: 100 }])
  assert.deepEqual(ops('mute the selected lane', project(), { lane: 'l-bass' }), [{ op: 'set_lane_muted', lane_id: 'l-bass', muted: true }])
  assert.deepEqual(ops('rename lane 3 to Lead 2'), [{ op: 'rename_lane', lane_id: 'l-vox', name: 'Lead 2' }])
})

test('chat grammar: mixer requests', () => {
  assert.deepEqual(ops('duck the bass with the drums'), [{ op: 'set_lane_sidechain', lane_id: 'l-bass', enabled: true, source_lane_id: 'l-drums' }])
  assert.deepEqual(ops('sidechain bass to drums at -30 dB ratio 6'), [{ op: 'set_lane_sidechain', lane_id: 'l-bass', enabled: true, source_lane_id: 'l-drums', threshold: -30, ratio: 6 }])
  assert.deepEqual(ops('turn off sidechain on bass'), [{ op: 'set_lane_sidechain', lane_id: 'l-bass', enabled: false }])
  assert.deepEqual(ops('add a gate on the lead vocal at -45 dB'), [{ op: 'set_lane_gate', lane_id: 'l-vox', enabled: true, threshold: -45 }])
  assert.deepEqual(ops('bypass the eq on bass'), [{ op: 'set_lane_bypass', lane_id: 'l-bass', stage: 'eq', bypassed: true }])
  assert.deepEqual(ops('add a bus called Drum group'), [{ op: 'add_bus', bus_id: 'bus1', name: 'Drum group' }])
  assert.deepEqual(ops('turn on the limiter at -1 dB'), [{ op: 'set_master_limiter', enabled: true, ceiling_db: -1 }])
  assert.deepEqual(ops('set reverb on the lead vocal to 30%'), [{ op: 'set_lane_reverb', lane_id: 'l-vox', mix: 0.3 }])
  assert.deepEqual(ops('eq bass low 3 high -2'), [{ op: 'set_lane_eq', lane_id: 'l-bass', low: 3, high: -2 }])
  assert.deepEqual(ops('compress the bass threshold -18 ratio 3'), [{ op: 'set_lane_comp', lane_id: 'l-bass', threshold: -18, ratio: 3 }])
  assert.deepEqual(ops('move the compressor first on bass'), [{ op: 'set_insert_order', lane_id: 'l-bass', order: ['comp', 'filter', 'bitcrush', 'dist', 'chorus', 'delay', 'eq'] }])
  const p = project(); p.proMix = X.normalizeProMix({ buses: [{ id: 'bus1', name: 'Verb' }] }, p.lanes.map((l) => l.id), M.defaultChannelSettings, X.sanitizeSettings)
  assert.deepEqual(ops('send the lead vocal to the verb bus at 40%', p), [{ op: 'set_lane_send', lane_id: 'l-vox', bus_id: 'bus1', level: 0.4 }])
  assert.deepEqual(ops('route drums to bus1', p), [{ op: 'set_lane_route', lane_id: 'l-drums', route: 'bus1' }])
})

test('chat grammar: what cannot be resolved is reported, not guessed; ops JSON still goes through the whitelist; every parsed plan builds', async () => {
  const keys = (t: string) => parse(t).problems.map((x) => x.key)
  assert.deepEqual(keys('make it sound better'), ['unknown'])
  assert.deepEqual(keys('mute'), ['which'])
  assert.deepEqual(keys('set the tempo'), ['needAmount'])
  assert.deepEqual(keys('duck the bass'), ['needSource'])
  assert.deepEqual(keys('fade in 2 seconds'), ['which'])
  assert.deepEqual(keys('move clip 9 on drums to 3 s'), ['noClip'])
  assert.deepEqual(keys(''), ['empty'])
  assert.deepEqual(keys('[not json'), ['badJson'])
  const j = parse('[{"op":"set_tempo","bpm":100}]'); assert.deepEqual(j.ops, [{ op: 'set_tempo', bpm: 100 }])
  await assert.rejects(A.buildPlan(project(), parse('[{"op":"delete_everything"}]').ops, deps), /not supported/)
  await assert.rejects(A.buildPlan(project(), parse('[{"op":"rename_lane","lane_id":"l-vox","name":"file:///etc/passwd"}]').ops, deps), /path or URL/)
  // a lane name that is also a word is found by whole word only
  const p = project(); p.lanes[0].name = 'Kick'
  assert.deepEqual(parse('mute the kickstart').problems.map((x) => x.key), ['which'])
  for (const t of ['mute drums', 'duck bass with drums', 'turn on the limiter', 'add a bus called Verb', 'set tempo to 90']) {
    const r = parse(t); const plan = await A.buildPlan(project(), r.ops, deps); assert.equal(plan.ops.length, 1, t)
  }
})
