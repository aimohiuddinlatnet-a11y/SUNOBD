// WP-24 UI logic against REAL live arrangement reports (tests/fixtures/wp24_precision_*.json: REAL-LIVE-REPORT from the
// live Precision runs on a synthetic fixture video, trimmed for size, engineering measurement, NO listening approval).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  accentKind, accentTrials, arrangementToSyncReport, barEditFacts, chanceView, compactReport, gridRefusalFacts, gridRows, hitRows, hitState, ladderBadge,
  nearChance, parseGateBody, summarize, targetChecks, toleranceBand,
} from '../src/components/score/studio/studioHits.ts'
import type { Arrangement, CueSheet, HitPoint } from '../src/api/videoScore.ts'

const load = (n: string) => JSON.parse(readFileSync(new URL(`./fixtures/wp24_precision_${n}.json`, import.meta.url), 'utf8')) as { _provenance: string; arrangement: Arrangement; export_gate: any }
const f030 = load('030s'), f060 = load('060s')
const sheetOf = (a: Arrangement): CueSheet => ({
  video_id: 'v', duration_us: 60_000_000, fps: '25/1', cues: [], target_curve_ref: null, global: {},
  hit_points: a.report.hits.map((h): HitPoint => ({ id: h.hit_id, cue_id: h.cue_id ?? 'c', target_us: h.target_us, kind: (h.kind ?? 'cut') as HitPoint['kind'], weight: 0.5, tolerance_ms: h.tolerance_ms ?? 40, snap: 'beat', achieved_us: null, error_ms: null, hit_class: h.hit_class })),
})
const band = toleranceBand('25/1')
const rowsOf = (a: Arrangement) => hitRows(sheetOf(a), arrangementToSyncReport(a), band, '25/1')

test('fixtures carry real-live provenance', () => {
  for (const f of [f030, f060]) { assert.match(f._provenance, /REAL-LIVE-REPORT/); assert.match(f._provenance, /NO listening approval/) }
})

test('PLACED_NOT_VERIFIED is its own state and is never counted as honoured (real 30 s run)', () => {
  assert.equal(hitState({ status: 'PLACED_NOT_VERIFIED', reason_code: 'ACCENT_INAUDIBLE_IN_MIX' }), 'placed')
  const rows = rowsOf(f030.arrangement)
  const placed = rows.filter((r) => r.state === 'placed').map((r) => r.hit.id)
  assert.deepEqual(placed, ['hit-005', 'hit-006', 'hit-008'])
  const s = summarize(rows, arrangementToSyncReport(f030.arrangement))
  assert.deepEqual(s.placedNotVerified, ['hit-005', 'hit-006', 'hit-008'])
  assert.deepEqual([s.eligible?.honoured, s.eligible?.total], [7, 10])      // same as the backend aggregates: 7/10, not 10/10
  assert.deepEqual([s.mandatory?.honoured, s.mandatory?.total], [4, 4])
  assert.equal(f030.arrangement.report.aggregates?.eligible_honoured, 7)
  const p = rows.find((r) => r.hit.id === 'hit-005')!
  assert.equal(ladderBadge(p), 'PLACED')
  assert.equal(p.reason, 'ACCENT_INAUDIBLE_IN_MIX')
  assert.equal(p.mix?.confirmed, false)
  assert.equal(p.mix?.reason, 'NO_ENERGY_STEP')
  assert.ok(typeof p.mix?.step_db === 'number' && p.mix.step_db < 6)
})

test('a mandatory hit that is only placed is unresolved for the summary and fails the mandatory target', () => {
  const a: Arrangement = JSON.parse(JSON.stringify(f030.arrangement))
  const m = a.report.hits.find((h) => h.hit_class === 'mandatory')!
  m.status = 'PLACED_NOT_VERIFIED'; m.reason_code = 'NO_CONFIRMED_EVENT'
  const rows = rowsOf(a)
  const s = summarize(rows, arrangementToSyncReport(a))
  assert.deepEqual([s.mandatory?.honoured, s.mandatory?.total], [3, 4])
  assert.ok(s.unresolvedMandatory.includes(m.hit_id))
  assert.ok(s.placedNotVerified.includes(m.hit_id))
  assert.equal(targetChecks(s, band).find((c) => c.key === 'mandatory')?.met, false)
  // the export gate view keeps the placed status so the dialog can say so
  const g = parseGateBody({ unresolved_mandatory: [{ hit_id: m.hit_id, status: 'PLACED_NOT_VERIFIED', reason_code: 'NO_CONFIRMED_EVENT' }] })
  assert.equal(g.items?.[0].status, 'PLACED_NOT_VERIFIED')
})

test('accent trials (+2/+4/+6 dB) and accent kind come straight from the report attempts', () => {
  const h = f030.arrangement.report.hits.find((x) => x.hit_id === 'hit-005')!
  const groups = accentTrials(h.attempts)
  assert.deepEqual(groups.map((g) => g.kind), ['impact', 'cymbal', 'sub_boom'])
  for (const g of groups) { assert.deepEqual(g.trials.map((t) => t.level_db), [2, 4, 6]); assert.ok(g.trials.every((t) => t.confirmed === false)) }
  assert.equal(accentKind(h.attempts), 'sub_boom')
  // an honoured accent in the 60 s run: audible kind recorded
  const ok = f060.arrangement.report.hits.find((x) => x.method === 'ACCENT_SYNTH' && x.status === 'HONOURED')!
  const og = accentTrials(ok.attempts).find((g) => g.honoured)!
  assert.equal(og.audibleKind, 'impact')
  assert.ok(og.trials.some((t) => t.confirmed === true && typeof t.flux_z === 'number'))
  assert.equal(ok.mix_confirmation?.confirmed, true)
})

test('60 s run: unresolved / placed rows keep their typed reasons, none counts as honoured', () => {
  const rows = rowsOf(f060.arrangement)
  const open = rows.filter((r) => r.state === 'unresolved' || r.state === 'placed')
  assert.equal(open.length, 10)
  assert.equal(rows.filter((r) => r.state === 'placed').length, 1)
  assert.deepEqual([...new Set(open.map((r) => r.reason))].sort(),
    ['ACCENT_DENSITY_CAP', 'ACCENT_INAUDIBLE_IN_MIX', 'CONTINUITY_REJECTED', 'GPU_BUDGET_EXHAUSTED', 'VERIFY_OUT_OF_TOLERANCE'])
  // the backend export gate names the placed mandatory hit as blocking, like the unresolved ones
  const gi = parseGateBody(f060.export_gate).items!
  assert.equal(gi.length, 10)
  assert.equal(gi.find((x) => x.status === 'PLACED_NOT_VERIFIED')?.hit_id, 'hit-015')
  const s = summarize(rows, arrangementToSyncReport(f060.arrangement))
  assert.deepEqual([s.mandatory?.honoured, s.mandatory?.total], [17, 27])
  assert.equal(s.unresolvedMandatory.length, 10)
  assert.equal(f060.export_gate.blocked, true)
  assert.equal(f060.arrangement.report.aggregates?.honoured_rule, 'WP-13 event AND WP-24 mix criterion on the final render')
})

test('BAR_EDIT_INFEASIBLE facts: gap to the honoured neighbour vs one bar', () => {
  const h = f060.arrangement.report.hits.find((x) => x.hit_id === 'hit-003')!
  const f = barEditFacts(h.attempts)!
  assert.ok(f && f.gapMs < f.barMs, 'the refusal is geometric: the gap is shorter than one bar')
  assert.equal(Math.round(f.gapMs), 305)
  assert.equal(barEditFacts(f060.arrangement.report.hits.find((x) => x.hit_id === 'hit-015')!.attempts), null)
  const g = gridRefusalFacts(f060.arrangement.report.hits.find((x) => x.hit_id === 'hit-015')!.attempts)!
  assert.deepEqual([g.refusal, g.genBpm], ['TEMPO_AMBIGUOUS', 82])
  assert.ok((g.driftPct as number) > 100)
})

test('arrangement grid facts per cue: measured vs requested bpm, drift, refusal', () => {
  const g30 = gridRows(f030.arrangement.report.cues)
  assert.equal(g30.length, 2)
  assert.ok(g30.every((r) => r.editable && r.refusal === null))
  assert.ok(Math.abs((g30[0].facts.bpm_measured as number) - 105.469) < 1e-6)
  assert.equal(g30[0].facts.gen_bpm, 104)
  const g60 = gridRows(f060.arrangement.report.cues)
  assert.equal(g60.length, 3)
  assert.deepEqual(g60.map((r) => r.refusal), [null, 'TEMPO_AMBIGUOUS', 'TEMPO_AMBIGUOUS'])
  assert.deepEqual(g60.map((r) => r.editable), [true, false, false])
  assert.ok((g60[1].driftPct as number) > 100)
  assert.deepEqual(gridRows(undefined), [])
})

test('chance level next to coverage: near-chance coverage is flagged, real coverage 70 % is not', () => {
  const c30 = chanceView(f030.arrangement.report.chance_level)!
  assert.ok(Math.abs((c30.eventPct as number) - 16.8) < 0.2 && c30.confirmPct === 12 && c30.toleranceMs === 40)
  const c60 = chanceView(f060.arrangement.report.chance_level)!
  assert.equal(c60.eventPct, 22); assert.equal(c60.confirmPct, 17)
  assert.equal(nearChance(70, c30), false)
  assert.equal(nearChance(20, c30), true)
  assert.equal(nearChance(null, c30), false)
  assert.equal(nearChance(30, null), false)
  assert.equal(chanceView(null), null)
  assert.equal(chanceView({ fraction: 0.4 })?.eventPct, 40)      // legacy shape still read
})

test('compact copy keeps the placed status and the mix facts, not media', () => {
  const c = compactReport(arrangementToSyncReport(f030.arrangement)!)
  const h = c.hits!.find((x) => x.hit_id === 'hit-005')!
  assert.equal(h.status, 'PLACED_NOT_VERIFIED')
  assert.equal(h.mix_confirmation?.reason, 'NO_ENERGY_STEP')
})
