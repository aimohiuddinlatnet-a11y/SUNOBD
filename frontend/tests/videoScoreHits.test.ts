// Precision UI logic (WP-23): hit state, tolerance band, coverage, before/after, policy rows, export gate, and the store's
// hit-class / correction / export-conflict behaviour against a stubbed fetch (a test double of the HTTP layer, not of results).
import { test, beforeEach } from 'node:test'
import assert from 'node:assert/strict'
import { createPinia, setActivePinia } from 'pinia'
import { useVideoScoreStore } from '../src/stores/videoScore.ts'
import {
  compareReports, conflictHitIds, curvePath, errorFrames, frameMs, hitRows, hitState, isLowering, percentile, policyRows, summarize,
  targetChecks, toleranceBand,
} from '../src/components/score/studio/studioHits.ts'
import type { CueSheet, HitPoint, SyncReport } from '../src/api/videoScore.ts'

const hit = (id: string, us: number, cls?: HitPoint['hit_class']): HitPoint => ({ id, cue_id: 'c1', target_us: us, kind: 'cut', weight: 0.5, tolerance_ms: 40, snap: 'beat', achieved_us: null, error_ms: null, ...(cls ? { hit_class: cls } : {}) })
const sheet = (hits: HitPoint[], fps = '25/1'): CueSheet => ({ video_id: 'v', duration_us: 30_000_000, fps, cues: [], hit_points: hits, target_curve_ref: null, global: {} })
const rep = (hits: Array<[string, string, number | null, string?]>, extra: Partial<SyncReport> = {}): SyncReport => ({
  render: 'final', hits: hits.map(([hit_id, status, error_ms, reason_code]) => ({ hit_id, status, error_ms, reason_code, target_us: 0, achieved_us: null })), ...extra,
})
const band = toleranceBand('25/1')

test('frame duration and the min(40 ms, 1 frame) band', () => {
  assert.equal(frameMs('25/1'), 40)
  assert.ok(Math.abs((frameMs('30000/1001') as number) - 33.3667) < 0.001)
  assert.equal(frameMs(''), null)
  assert.equal(frameMs('0/1'), null)
  assert.equal(toleranceBand('25/1').ms, 40)
  assert.ok(Math.abs(toleranceBand('30000/1001').ms - 33.3667) < 0.001)
  assert.equal(toleranceBand('24/1').ms, 40)          // 41.67 ms frame: the 40 ms cap is the stricter
  assert.equal(toleranceBand('60/1').ms, 1000 / 60)   // frame stricter than the cap
  const nofps = toleranceBand('')
  assert.deepEqual([nofps.ms, nofps.frameKnown], [40, false])
  assert.equal(errorFrames(20, '25/1'), 0.5)
  assert.equal(errorFrames(null, '25/1'), null)
  assert.equal(errorFrames(20, ''), null)
})

test('hit state: only HONOURED is honoured; unknown or absent is unmeasured; mode exclusion is not unresolved', () => {
  assert.equal(hitState({ status: 'HONOURED' }), 'honoured')
  assert.equal(hitState({ status: 'OUT_OF_TOLERANCE' }), 'unresolved')
  assert.equal(hitState({ status: 'NO_ONSET_MEASURED' }), 'unresolved')
  assert.equal(hitState({ status: 'NO_ANCHOR', reason_code: 'MODE_EXCLUDED' }), 'excluded')
  assert.equal(hitState({ status: 'USER_ACCEPTED_UNRESOLVED' }), 'accepted')
  assert.equal(hitState({}), 'unmeasured')
  assert.equal(hitState(null), 'unmeasured')
})

test('lowering a mandatory hit needs confirmation; raising or keeping does not', () => {
  assert.equal(isLowering('mandatory', 'preferred'), true)
  assert.equal(isLowering('mandatory', 'optional'), true)
  assert.equal(isLowering('preferred', 'optional'), false)
  assert.equal(isLowering('optional', 'mandatory'), false)
  assert.equal(isLowering('mandatory', 'mandatory'), false)
})

test('percentile is linear-interpolated like numpy', () => {
  assert.equal(percentile([], 0.5), null)
  assert.equal(percentile([1, 3], 0.5), 2)
  assert.equal(percentile([0, 10, 20, 30, 40], 0.95), 38)
})

test('coverage: mandatory never dropped; optional separate; errors only from measured hits', () => {
  const s = sheet([hit('a', 1_000_000, 'mandatory'), hit('b', 2_000_000, 'mandatory'), hit('c', 3_000_000, 'preferred'), hit('d', 4_000_000, 'optional'), hit('e', 5_000_000, 'preferred')])
  const r = rep([['a', 'HONOURED', 4], ['b', 'NO_ONSET_MEASURED', null, 'NO_ONSET_MEASURED'], ['c', 'HONOURED', -10], ['d', 'OUT_OF_TOLERANCE', 90], ['e', 'NO_ANCHOR', null, 'MODE_EXCLUDED']])
  const rows = hitRows(s, r, band, '25/1')
  const sum = summarize(rows, r)
  assert.deepEqual(sum.mandatory, { honoured: 1, total: 2 })
  assert.deepEqual(sum.eligible, { honoured: 2, total: 3 })   // the excluded preferred hit is out of mode scope
  assert.deepEqual(sum.optional, { honoured: 0, total: 1 })
  assert.equal(sum.measured, 3)
  assert.equal(sum.unmeasured, 2)
  assert.equal(sum.maxAbsMs, 90)
  assert.equal(sum.medianAbsMs, 10)
  assert.equal(sum.maxMandatoryAbsMs, 4)
  assert.deepEqual(sum.unresolvedMandatory, ['b'])
  assert.equal(sum.render, 'final')
  const checks = Object.fromEntries(targetChecks(sum, band).map((c) => [c.key, c.met]))
  assert.deepEqual(checks, { mandatory: false, eligible: false, median: true, maxMandatory: true })
})

test('a mandatory hit excluded by the mode still counts in the mandatory denominator', () => {
  const s = sheet([hit('a', 1_000_000, 'mandatory')])
  const r = rep([['a', 'NO_ANCHOR', null, 'MODE_EXCLUDED']])
  const sum = summarize(hitRows(s, r, band, '25/1'), r)
  assert.deepEqual(sum.mandatory, { honoured: 0, total: 1 })
  assert.deepEqual(sum.unresolvedMandatory, ['a'])
})

test('no report and no classes: nothing is invented', () => {
  const s = sheet([hit('a', 1_000_000), hit('b', 2_000_000)])
  const rows = hitRows(s, null, band, '25/1')
  assert.ok(rows.every((x) => x.state === 'unmeasured' && x.errorMs === null && x.withinBand === null && x.cls === null))
  const sum = summarize(rows, null)
  assert.equal(sum.mandatory, null)
  assert.equal(sum.eligible, null)
  assert.equal(sum.medianAbsMs, null)
  assert.equal(sum.render, null)
  assert.equal(sum.classesReported, false)
  assert.deepEqual(targetChecks(sum, band).map((c) => c.met), [null, null, null, null])
})

test('band membership uses the measured error, inclusive at the edge', () => {
  const s = sheet([hit('a', 1, 'mandatory'), hit('b', 2, 'mandatory')])
  const rows = hitRows(s, rep([['a', 'HONOURED', 40], ['b', 'OUT_OF_TOLERANCE', -40.1]]), band, '25/1')
  assert.deepEqual(rows.map((x) => x.withinBand), [true, false])
})

test('before / after compares per hit and flags unlike renders and configs', () => {
  const s = sheet([hit('a', 1_000_000, 'mandatory'), hit('b', 2_000_000, 'mandatory'), hit('c', 3_000_000, 'preferred')])
  const before = rep([['a', 'OUT_OF_TOLERANCE', 80], ['b', 'HONOURED', 5], ['c', 'HONOURED', 30]], { policy: { config_hash: 'h1' } })
  const after = rep([['a', 'HONOURED', 6], ['b', 'OUT_OF_TOLERANCE', 60], ['c', 'HONOURED', 12]], { policy: { config_hash: 'h2' }, render: 'preview' })
  const c = compareReports(s, before, after, band, '25/1')
  assert.deepEqual(c.rows.map((r) => r.change), ['resolved', 'lost', 'improved'])
  assert.equal(c.sameRender, false)
  assert.equal(c.sameConfig, false)
  assert.deepEqual(c.before.mandatory, { honoured: 1, total: 2 })
  assert.deepEqual(c.after.mandatory, { honoured: 1, total: 2 })
})

test('policy rows come from the served config, with the Precision proposal marked pending', () => {
  assert.deepEqual(policyRows(null), [])
  const cfg = { config_hash: 'abc', pending_owner_approval: ['precision.stretch_limit'], config: { modes: {
    emotional: { stretch_limit: 0.03, slew_limit: 0.03, max_bar_edits: 0, min_hit_confidence: 0.5, stretch_limit_status: 'DESIGN_PROPOSAL' },
    scene_sync: { stretch_limit: 0.06, slew_limit: 0.03, max_bar_edits: 2, min_hit_confidence: 0.6, stretch_limit_status: 'OWNER_REQUIREMENT' },
    precision: { stretch_limit: 0.08, slew_limit: 0.03, max_bar_edits: 4, min_hit_confidence: 0.7, stretch_limit_status: 'PENDING_OWNER_APPROVAL' } } } }
  const rows = policyRows(cfg as any)
  assert.deepEqual(rows.map((r) => [r.mode, r.stretchPct, r.slewPct, r.pendingOwner]), [['emotional', 3, 3, false], ['scene_sync', 6, 3, false], ['precision', 8, 3, true]])
})

test('conflict ids are read from the shapes a 409 may use; unknown shapes give null', () => {
  assert.deepEqual(conflictHitIds({ unresolved_mandatory: ['a', 'b'] }), ['a', 'b'])
  assert.deepEqual(conflictHitIds({ details: { hits: [{ hit_id: 'x' }, { id: 'y' }] } }), ['x', 'y'])
  assert.equal(conflictHitIds({ code: 'ARRANGEMENT_CONFLICT' }), null)
  assert.equal(conflictHitIds(null), null)
})

test('curvePath handles short and out-of-range input', () => {
  assert.equal(curvePath([0.5], 100, 10), '')
  assert.equal(curvePath(null, 100, 10), '')
  assert.equal(curvePath([0, 2], 100, 10), 'M0.0 10.0 L100.0 0.0')
})

// ---- store ----
type Call = { url: string; method: string; body: any }
let calls: Call[] = []
let handler: (c: Call) => { status: number; body?: unknown } = () => ({ status: 200, body: {} })
const settings = { genre: '', mood: '', instruments: [], tempo_bpm: null, intensity: 0.5, opening: '', development: '', climax_us: null, climax_scene_id: null, ending: 'fade', vocal: false, reference_traits: [], sync_strength: 0.5, ducking: { depth_db: 9, attack_ms: 80, release_ms: 400 } }
const cue = { id: 'c1', idx: 0, start_us: 0, end_us: 10_000_000, scene_ids: [], title: 'A', role: 'intro', prompt: '', tempo_bpm: null, key: null, instruments: [], intensity_start: 0.5, intensity_end: 0.5, vocal: false, lyrics: '', seed: null, locked: false, gen_status: 'none', take_id: null, take_ids: [] }
const full = { video_id: 'v1', duration_us: 60_000_000, fps: '25/1', cues: [cue], hit_points: [hit('h1', 1_000_000, 'mandatory')], target_curve_ref: null, global: {} }
const stateOf = (rev: string) => ({ project: { id: 'p1', video_id: 'v1', name: 'P', mode: 'precision', current_revision_id: rev, settings }, cuesheet: full, revisionId: rev, targetCurve: null, canUndo: false, canRedo: false })
const attest = { thirdPartyMusicPresent: false, allowReferenceAudio: false, thirdPartyMusicLicensed: false }

beforeEach(() => {
  setActivePinia(createPinia())
  calls = []
  handler = () => ({ status: 200, body: {} })
  ;(globalThis as any).fetch = async (url: string, init?: RequestInit) => {
    const call: Call = { url, method: init?.method ?? 'GET', body: typeof init?.body === 'string' ? JSON.parse(init.body) : init?.body }
    calls.push(call)
    const r = handler(call)
    return new Response(r.body === undefined ? '' : JSON.stringify(r.body), { status: r.status, headers: { 'Content-Type': 'application/json' } })
  }
})

test('store: a class change is a hit.update op with hit_class only (the backend marks it user-owned)', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  handler = () => ({ status: 200, body: { revision_id: 'r2', seq: 2, cuesheet: full, can_undo: true, can_redo: false, target_curve: null } })
  assert.equal(await s.setHitClass('h1', 'preferred'), true)
  assert.equal(calls[0].method, 'PUT')
  assert.deepEqual(calls[0].body.ops, [{ op: 'hit.update', hit_id: 'h1', fields: { hit_class: 'preferred' } }])
})

test('store: a correction against a server without the endpoint shows the unavailable state and claims nothing', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  await s.confirmAttestation(attest)
  handler = () => ({ status: 404, body: { detail: 'Not Found' } })
  await s.requestCorrection('h1', 'auto', true)
  assert.equal(s.arrangement, 'unavailable')
  assert.equal(s.correction?.status, 'unavailable')
  assert.equal(s.backend, 'unknown')   // the rest of the studio stays usable
  assert.equal(calls.filter((c) => c.url.includes('/jobs/')).length, 0)
})

const outcome = (id: string, status: string, err: number | null, extra: Record<string, unknown> = {}) => ({ hit_id: id, target_us: 1_000_000, hit_class: 'mandatory', status, error_ms: err, measured_us: err === null ? null : 1_000_000 + err * 1000, tolerance_ms: 40, ...extra })
const arrangementBody = (id: string, hits: unknown[], extra: Record<string, unknown> = {}) => ({ arrangement: { arrangement_id: id, project_id: 'p1', revision_id: 'r2', current: true, stale: false, kind: 'correct', status: 'done', mode: 'precision', config_hash: 'cfg1234567890ab', parent_id: null, report: { measured_on: 'final_render', sample_rate: 48000, fps: 25, hits, gpu: { calls: 2, wall_s: 30, budget: { max_calls: 12, max_wall_s: 420 } }, ...extra } }, export_gate: { blocked: false, unresolved_mandatory: [] } })

test('store: a correction posts only {strategy}; the job ending is not success: the new arrangement report decides, the before report is kept', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  await s.confirmAttestation(attest)
  s.syncReport = rep([['h1', 'UNRESOLVED', 90]])
  let arrangements = 0
  handler = (c) => {
    if (c.url.endsWith('/hits/h1/correct')) return { status: 202, body: { job_id: 'j9' } }
    if (c.url.includes('/jobs/')) return { status: 200, body: { job: { id: 'j9', status: 'done', error: null, result: {} } } }
    if (c.url.endsWith('/arrangement')) { arrangements++; return { status: 200, body: arrangementBody('a2', [outcome('h1', 'UNRESOLVED', 70, { reason_code: 'VERIFY_OUT_OF_TOLERANCE' })]) } }
    if (c.url.endsWith('/takes')) return { status: 200, body: { items: [] } }
    return { status: 200, body: { project: { ...stateOf('r2').project, revision_id: 'r2', seq: 2, cuesheet: full, can_undo: false, can_redo: false, target_curve: null } } }
  }
  await s.requestCorrection('h1', 'repaint')
  const call = calls.find((c) => c.url.endsWith('/correct'))!
  assert.deepEqual(call.body, { strategy: 'repaint' })
  assert.equal(s.correction?.status, 'done')
  assert.equal(arrangements, 1)
  assert.equal(s.baselineReport?.hits?.[0].error_ms, 90)
  assert.equal(s.syncReport?.source, 'arrangement')
  assert.equal(s.syncReport?.render, 'final')
  assert.equal(s.hitRows[0].state, 'unresolved')   // still unresolved: the job finishing is not success
  assert.equal(s.hitRows[0].reason, 'VERIFY_OUT_OF_TOLERANCE')
})

test('store: a server without the arrangement router shows the unavailable state and claims nothing', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  handler = () => ({ status: 404, body: { detail: 'Not Found' } })
  assert.equal(await s.planArrangement(), false)
  assert.equal(s.arrangement, 'unavailable')
  assert.equal(s.preflight, null)
})

test('store: plan-only calls the CPU preflight route and no job; the preflight is tied to the revision it was computed on', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  const pre = { ok_for_gpu: false, cues: [], blocking_conflicts: [{ id: 'k1', code: 'DENSITY_CONFLICT', hit_ids: ['h1'], alternatives: [{ id: 'a1', kind: 'ALT_TEMPO', description: 'slower tempo' }] }], conflicts: [] }
  handler = () => ({ status: 200, body: { schema_version: 1, preflight: pre } })
  assert.equal(await s.planArrangement(), true)
  assert.equal(calls.length, 1)
  assert.equal(calls[0].method, 'POST')
  assert.ok(calls[0].url.endsWith('/projects/p1/arrangement/plan'))
  assert.equal(s.preflightCurrent, true)
  assert.equal(s.preflight?.data.blocking_conflicts[0].alternatives?.[0].kind, 'ALT_TEMPO')
  s.applyState(stateOf('r2') as any)
  assert.equal(s.preflightCurrent, false)   // an edit makes the preflight stale
})

test('store: arrange sends the options, follows the job with progress and loads the finished arrangement with its GPU use', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  await s.confirmAttestation(attest)
  let polls = 0
  handler = (c) => {
    if (c.url.endsWith('/arrange')) return { status: 202, body: { job_id: 'ja', job_ids: ['ja'], replayed: false, preflight: { ok_for_gpu: true, blocking_conflicts: [], conflicts: [] } } }
    if (c.url.includes('/jobs/')) { polls++; return { status: 200, body: { job: { id: 'ja', status: polls < 2 ? 'running' : 'done', stage: 'generate', progress: 0.4, error: null, result: { gpu: { calls: 3, wall_s: 50, budget: { max_calls: 12, max_wall_s: 420 } } } } } } }
    if (c.url.endsWith('/arrangement')) return { status: 200, body: arrangementBody('a1', [outcome('h1', 'HONOURED', 4, { method: 'ACCENT_SYNTH' })], { accent_layer: true, accent_label: 'synthetic accent', aggregates: { mandatory_total: 1, mandatory_honoured: 1, methods: { ACCENT_SYNTH: 1 } } }) }
    if (c.url.endsWith('/takes')) return { status: 200, body: { items: [] } }
    return { status: 200, body: { project: { ...stateOf('r1').project, revision_id: 'r1', seq: 1, cuesheet: full, can_undo: false, can_redo: false, target_curve: null } } }
  }
  await s.startArrange({ generate: 'missing', accents: false, ai_accents: false, repaint: false, require_feasible: true, gpu_budget: { max_calls: undefined, max_wall_s: undefined } })
  const call = calls.find((c) => c.url.endsWith('/arrange'))!
  assert.equal(call.body.require_feasible, true)
  assert.equal(call.body.gpu_budget, undefined)   // an empty budget is not sent: the server caps apply
  assert.equal(s.arrangeJob?.status, 'done')
  assert.equal(s.gpuUse?.calls, 3)
  assert.equal(s.accentSource, 'synthetic')
  assert.equal(s.hitRows[0].method, 'ACCENT_SYNTH')
  assert.equal(s.preflight?.data.ok_for_gpu, true)
})

test('store: arrange refused with 409 ARRANGEMENT_CONFLICT queues nothing and keeps the preflight for display', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  await s.confirmAttestation(attest)
  const pre = { ok_for_gpu: false, blocking_conflicts: [{ id: 'k1', code: 'DENSITY_CONFLICT', hit_ids: ['h1'] }], conflicts: [{ id: 'k1', code: 'DENSITY_CONFLICT', hit_ids: ['h1'] }] }
  handler = () => ({ status: 409, body: { schema_version: 1, error: { code: 'ARRANGEMENT_CONFLICT', message: 'preflight has blocking conflicts', hint: '' }, preflight: pre } })
  await s.startArrange({ generate: 'missing', accents: false, ai_accents: false, repaint: false, require_feasible: true })
  assert.equal(s.arrangeJob, null)
  assert.equal(s.arrangeRefused, 'preflight has blocking conflicts')
  assert.equal(s.preflight?.data.blocking_conflicts.length, 1)
  assert.equal(s.error, null)
  assert.equal(calls.filter((c) => c.url.includes('/jobs/')).length, 0)
})

test('store: the before report persists per project in localStorage as ids, numbers and codes only', async () => {
  const mem = new Map<string, string>()
  ;(globalThis as any).localStorage = { getItem: (k: string) => mem.get(k) ?? null, setItem: (k: string, v: string) => { mem.set(k, v) }, removeItem: (k: string) => { mem.delete(k) } }
  try {
    const s = useVideoScoreStore()
    s.applyState(stateOf('r1') as any)
    s.syncReport = { ...rep([['h1', 'UNRESOLVED', 90]]), source: 'arrangement', arrangement_id: 'a1' }
    s.pinBaseline()
    const raw = mem.get('l23.videoScore.before.p1')!
    assert.ok(raw)
    const saved = JSON.parse(raw)
    assert.equal(saved.hits[0].error_ms, 90)
    assert.equal(saved.hits[0].attempts, undefined)       // no free text from the report
    assert.ok(!/prompt|audio|path/i.test(raw))
    setActivePinia(createPinia())
    const s2 = useVideoScoreStore()
    handler = (c) => {
      if (c.url.endsWith('/arrangement')) return { status: 404, body: { schema_version: 1, error: { code: 'INVALID_INPUT', message: 'no arrangement yet', hint: '' } } }
      if (c.url.endsWith('/takes')) return { status: 200, body: { items: [] } }
      if (c.url.includes('/projects/p1')) return { status: 200, body: { project: { ...stateOf('r1').project, revision_id: 'r1', seq: 1, cuesheet: full, can_undo: false, can_redo: false, target_curve: null } } }
      return { status: 200, body: { asset: { id: 'v1', status: 'ready' }, scenes: [{ id: 's' }], visual_curve: null, dialogue_regions: [] } }
    }
    await s2.loadProject('p1')
    assert.equal(s2.baselineReport?.hits?.[0].error_ms, 90)
    assert.equal(s2.arrangement, 'ok')      // 404 INVALID_INPUT = none yet, not "unavailable"
    assert.equal(s2.arrangementRec, null)
    s2.clearBaseline()
    assert.equal(mem.has('l23.videoScore.before.p1'), false)
  } finally { delete (globalThis as any).localStorage }
})

test('store: export 409 ARRANGEMENT_CONFLICT is a gate, not an error; accepting resends with accept_unresolved', async () => {
  const s = useVideoScoreStore()
  s.applyState(stateOf('r1') as any)
  await s.confirmAttestation(attest)
  let first = true
  handler = (c) => {
    if (c.url.endsWith('/export')) {
      if (first) { first = false; return { status: 409, body: { schema_version: 1, error: { code: 'ARRANGEMENT_CONFLICT', message: 'unresolved mandatory hits block export', hint: '' }, arrangement_id: 'a1', unresolved_mandatory: [{ hit_id: 'h1', cue_id: 'c1', target_us: 1_000_000, reason_code: 'STRETCH_LIMIT', status: 'UNRESOLVED', alternatives: [{ source: 'arranger', kind: 'REQUEST_CORRECTION', description: 'run a correction', strategies: ['warp'] }] }] } } }
      return { status: 202, body: { job_id: 'e1' } }
    }
    if (c.url.includes('/jobs/')) return { status: 200, body: { job: { id: 'e1', status: 'done', error: null, result: { artifacts: [{ artifact_id: 'a1' }] } } } }
    return { status: 200, body: {} }
  }
  const req = { formats: ['wav' as const], stems: false, video: null, interchange: [] }
  await s.exportAll(req)
  assert.equal(s.error, null)
  assert.deepEqual(s.exportConflict?.hitIds, ['h1'])
  assert.equal(s.exportConflict?.arrangementId, 'a1')
  assert.equal(s.exportConflict?.items?.[0].reason_code, 'STRETCH_LIMIT')
  assert.equal(s.exportState.status, 'idle')
  assert.equal(calls.filter((c) => c.url.endsWith('/export')).length, 1)
  assert.equal(calls[0].body.accept_unresolved, undefined)
  await s.exportAcceptingUnresolved(['h1'], '  Ana ')
  const second = calls.filter((c) => c.url.endsWith('/export'))[1]
  assert.deepEqual(second.body.accept_unresolved, ['h1'])
  assert.equal(second.body.author, 'Ana')
  assert.equal(s.exportConflict, null)
  assert.equal(s.exportState.status, 'done')
})

test('store: accepting nothing sends nothing', async () => {
  const s = useVideoScoreStore()
  assert.equal(await s.exportAcceptingUnresolved(['h1']), false)
  assert.equal(calls.length, 0)
})

// ---- arrangement contract helpers (docs/VID_ARRANGEMENT_API.md) ----
import { accentProvenance, arrangementToSyncReport, flattenAlternatives, ladderBadge, parseGateBody } from '../src/components/score/studio/studioHits.ts'
import { readFileSync } from 'node:fs'

test('arrangement report -> measured report: final render only when the backend says so; extras and alternatives are carried', () => {
  const a: any = { arrangement_id: 'a1', mode: 'precision', config_hash: 'abc', current: true, stale: false, report: { measured_on: 'final_render', sample_rate: 48000, fps: 25, hits: [
    { hit_id: 'h1', target_us: 1_000_000, status: 'HONOURED', method: 'WARP', measured_us: 1_010_000, error_ms: 10, error_frames: 0.25, tolerance_ms: 40, event_confidence: 0.9 },
    { hit_id: 'h2', target_us: 2_000_000, status: 'UNRESOLVED', reason_code: 'STRETCH_LIMIT', error_ms: null, measured_us: null, alternatives: [
      { source: 'preflight', conflict_id: 'k', code: 'DENSITY_CONFLICT', alternatives: [{ id: 'x1', kind: 'ALT_TEMPO', description: 'slower' }] },
      { source: 'arranger', kind: 'REQUEST_CORRECTION', strategies: ['warp', 'repaint'], description: 'correct it' }] }] } }
  const r = arrangementToSyncReport(a)!
  assert.equal(r.render, 'final')
  assert.equal(r.hits![0].achieved_us, 1_010_000)
  assert.equal(r.hits![0].method, 'WARP')
  assert.deepEqual(r.reasons, { STRETCH_LIMIT: 1 })
  assert.deepEqual(r.hits![1].alternatives!.map((x) => x.code), ['ALT_TEMPO', 'REQUEST_CORRECTION'])
  assert.match(r.hits![1].alternatives![1].label!, /warp, repaint/)
  a.report.measured_on = 'cue_level'
  assert.equal(arrangementToSyncReport(a)!.render, undefined)   // never claimed as final
  assert.equal(arrangementToSyncReport(null), null)
  assert.equal(flattenAlternatives(null).length, 0)
})

test('ladder badge: the step that honoured a hit, UNRESOLVED otherwise; synthetic accents stay labelled; no report gives NONE', () => {
  assert.equal(ladderBadge({ state: 'honoured', method: 'BAR_EDIT' }), 'BAR_EDIT')
  assert.equal(ladderBadge({ state: 'honoured', method: 'ACCENT_SYNTH' }), 'ACCENT_SYNTH')
  assert.equal(ladderBadge({ state: 'honoured', method: null }), 'NONE')
  assert.equal(ladderBadge({ state: 'unresolved', method: null }), 'UNRESOLVED')
  assert.equal(ladderBadge({ state: 'accepted', method: null }), 'ACCEPTED')
  assert.equal(ladderBadge({ state: 'unmeasured', method: null }), 'NONE')
  const arr = (methods: Record<string, number>, layer = true): any => ({ report: { accent_layer: layer, aggregates: { methods }, hits: [] } })
  assert.equal(accentProvenance(arr({ ACCENT_SYNTH: 2 })), 'synthetic')
  assert.equal(accentProvenance(arr({ ACCENT_SYNTH: 1, ACCENT_AI: 1 })), 'ai')
  assert.equal(accentProvenance(arr({}, false)), null)
})

test('409 body: the documented top-level keys are read; the older nested shape still works; unknown gives no items', () => {
  const g = parseGateBody({ schema_version: 1, error: { code: 'ARRANGEMENT_CONFLICT' }, arrangement_id: 'a9', unresolved_mandatory: [{ hit_id: 'h1', reason_code: 'NOT_ARRANGED', status: 'UNRESOLVED' }] })
  assert.equal(g.arrangementId, 'a9')
  assert.equal(g.items![0].reason_code, 'NOT_ARRANGED')
  assert.deepEqual(parseGateBody({ error: { details: { unresolved_mandatory: ['h2'] } } }).items, [{ hit_id: 'h2' }])
  assert.equal(parseGateBody({ error: { code: 'X' } }).items, null)
  assert.deepEqual(conflictHitIds({ unresolved_mandatory: [{ hit_id: 'h1' }], arrangement_id: 'a' }), ['h1'])
})

test('hit row tolerance: a report tolerance_ms is the hit\'s own band', () => {
  const s = sheet([hit('a', 1, 'mandatory')])
  const r = rep([['a', 'UNRESOLVED', 30]]); (r.hits![0] as any).tolerance_ms = 20
  assert.equal(hitRows(s, r, band, '25/1')[0].withinBand, false)
})

test('B023: the Precision mode help never says hits are dropped; it states the mandatory-hit guarantee (en and bn draft)', () => {
  const read = (f: string) => readFileSync(new URL(`../src/locales/${f}.ts`, import.meta.url), 'utf8')
  const en = read('en')
  const hint = /precisionHint: '([^']*)'/.exec(en)![1]
  assert.ok(!/dropped/i.test(hint), hint)
  assert.match(hint, /never silently removed/)
  assert.match(hint, /blocks export/)
  assert.match(hint, /Optional hits may be left out/)
  assert.match(read('bn.scoreStudio'), /precisionHint: '[^']*বাধ্যতামূলক[^']*'/)
  assert.ok(!/hits that need too much stretch are dropped/i.test(en))
})

test('the client route table lists every arrangement route (checked against the backend by test_wp11_ui_contract.py)', () => {
  const src = readFileSync(new URL('../src/api/videoScore.ts', import.meta.url), 'utf8')
  const table = src.split('ROUTE_TABLE_BEGIN')[1].split('ROUTE_TABLE_END')[0]
  for (const row of ['POST   /projects/{id}/arrange ', 'GET    /projects/{id}/arrangement ', 'POST   /projects/{id}/arrangement/plan', 'GET    /projects/{id}/arrangement/accents/audio', 'POST   /projects/{id}/hits/{hit}/correct']) assert.ok(table.includes(row), row)
  assert.ok(!/PENDING-API/.test(src))
})
