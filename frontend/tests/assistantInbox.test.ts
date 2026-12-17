// Assistant inbox (audio/mixPro/assistantInbox.ts): a plan queued by the user's own Claude client becomes the same Plan as a
// typed request, bound to the project revision; stale / unknown / oversize entries are refused; nothing is applied here.
// Also the drift guard: backend/app/assistant_ops_spec.json (the backend's copy of the whitelist) must equal opsSpec().
import { test } from 'node:test'
import { register } from 'node:module'
import assert from 'node:assert/strict'
import fs from 'node:fs'

register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s,c,n){try{return await n(s,c)}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND'||!/^\\.\\.?\\//.test(s))throw e;try{return await n(s+'.ts',c)}catch{return n(s+'/index.ts',c)}}}`))
const M = await import('../src/audio/mixerEngine.ts')
const A = await import('../src/audio/mixPro/assistantOps.ts')
const I = await import('../src/audio/mixPro/assistantInbox.ts')
const X = await import('../src/audio/mixPro/proMix.ts')
import type { TimelineProject } from '../src/audio/timelineTypes.ts'

let counter = 0
const deps = { newId: () => `id${++counter}`, busBase: M.defaultChannelSettings, sanitize: X.sanitizeSettings, now: () => 1_000_000 }
function project(): TimelineProject {
  const lane = (id: string, name: string, clips: unknown[]) => ({ id, name, clips, settings: M.defaultChannelSettings() })
  return {
    version: 1, pxPerSecond: 40, bpm: 120, snapEnabled: true, master: M.defaultMasterSettings(),
    lanes: [lane('l-drums', 'Drums', [{ id: 'c1', sourceLabel: 'kick loop', sourceUrl: 'u1', timelineStart: 0, trimStart: 0, trimEnd: 8 }]), lane('l-bass', 'Bass', [])],
  } as unknown as TimelineProject
}
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T

test('the backend whitelist copy equals the editor whitelist (drift guard)', () => {
  const file = JSON.parse(fs.readFileSync(new URL('../../backend/app/assistant_ops_spec.json', import.meta.url), 'utf8'))
  assert.deepEqual(file, JSON.parse(JSON.stringify(A.opsSpec())), 'regenerate backend/app/assistant_ops_spec.json from opsSpec()')
})

test('a queued entry becomes a pending plan bound to the revision; the project is untouched', async () => {
  const p = project(), before = JSON.stringify(p)
  const rev = await A.projectRevision(p)
  const r = await I.receiveEntry({ id: 'ib_1', summary: 'mute the drums', ops: [{ op: 'set_lane_muted', lane_id: 'l-drums', muted: true }], base_revision: rev }, p, deps)
  assert.equal(r.kind, 'plan')
  if (r.kind !== 'plan') return
  assert.equal(r.plan.source, 'claude'); assert.equal(r.plan.inboxId, 'ib_1'); assert.equal(r.plan.summary, 'mute the drums')
  assert.equal(r.plan.state, 'pending'); assert.equal(r.plan.revision, rev); assert.match(r.plan.hash, /^[0-9a-f]{64}$/)
  assert.equal(JSON.stringify(p), before)
  // the confirmation path is the editor's own: the right hash applies, a wrong hash, a replay and a moved project do not
  const store = new A.PlanStore(); store.add(r.plan)
  await assert.rejects(A.confirmPlan(store, r.plan.id, 'f'.repeat(64), p, deps), (e: { code: string }) => e.code === 'HASH_MISMATCH')
  const moved = clone(p); moved.bpm = 99
  await assert.rejects(A.confirmPlan(store, r.plan.id, r.plan.hash, moved, deps), (e: { code: string }) => e.code === 'STALE_REVISION')
  const ok = await A.confirmPlan(store, r.plan.id, r.plan.hash, p, deps)
  assert.equal(ok.project.lanes[0].settings.muted, true)
  await assert.rejects(A.confirmPlan(store, r.plan.id, r.plan.hash, p, deps), (e: { code: string }) => e.code === 'USED')
})

test('refusals: stale base revision, unknown op, bad value, oversize, path-like name, missing lane', async () => {
  const p = project()
  const rev = await A.projectRevision(p)
  const bad = async (ops: unknown, base: string | null, resolution: string, re: RegExp) => {
    const r = await I.receiveEntry({ id: 'ib_x', summary: '', ops, base_revision: base }, p, deps)
    assert.equal(r.kind, 'refused'); if (r.kind === 'refused') { assert.equal(r.resolution, resolution); assert.match(r.code + ' ' + r.detail, re) }
  }
  const ok = [{ op: 'set_tempo', bpm: 100 }]
  await bad(ok, 'e'.repeat(64), 'stale', /STALE_REVISION/)
  await bad([{ op: 'run_shell', cmd: 'del' }], rev, 'invalid', /not supported/)
  await bad([{ op: 'set_tempo', bpm: 5000 }], rev, 'invalid', /bpm/)
  await bad(Array.from({ length: 26 }, () => ({ op: 'set_tempo', bpm: 100 })), rev, 'invalid', /1 to 25/)
  await bad([{ op: 'rename_lane', lane_id: 'l-bass', name: 'C:\\Users\\x\\a.wav' }], rev, 'invalid', /path or URL/)
  await bad([{ op: 'set_lane_muted', lane_id: 'nope', muted: true }], rev, 'invalid', /NOT_FOUND/)
  await bad('mute everything', rev, 'invalid', /1 to 25/)
  // a project edited after the plan was made is stale even if the client never gave a base revision: Confirm re-checks it
  const r = await I.receiveEntry({ id: 'ib_y', summary: '', ops: ok, base_revision: null }, p, deps)
  assert.equal(r.kind, 'plan')
})

test('the context shows the revision always and names and ids only when the user shares the outline', async () => {
  const p = project()
  const hidden = await I.buildContext(p, false)
  assert.match(hidden.revision, /^[0-9a-f]{64}$/); assert.equal(hidden.share_outline, false)
  assert.ok(hidden.lanes.every((l) => l.name === '' && l.clips.length === 0))
  assert.equal(hidden.clip_count, 1)                                           // counts are reported even when names are not
  assert.ok(!JSON.stringify(hidden).includes('kick loop') && !JSON.stringify(hidden).includes('Drums'))
  const shown = await I.buildContext(p, true)
  assert.equal(shown.lanes[0].name, 'Drums'); assert.equal(shown.lanes[0].clips[0].label, 'kick loop'); assert.equal(shown.lanes[0].clips[0].end, 8)
  assert.equal(shown.revision, hidden.revision)
})
