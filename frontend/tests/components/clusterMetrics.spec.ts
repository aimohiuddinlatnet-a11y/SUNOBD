// WP-26 UI: dense-cut cluster panel, separate metrics panel and plain-language reason help, mounted with REAL live reports
// (REAL-LIVE-REPORT, synthetic video, no listening approval) in English and Bangla.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createPinia, setActivePinia } from 'pinia'
import { describe, expect, it } from 'vitest'
import ClusterPanel from '../../src/components/score/studio/ClusterPanel.vue'
import MetricsPanel from '../../src/components/score/studio/MetricsPanel.vue'
import ReasonHelp from '../../src/components/score/studio/ReasonHelp.vue'
import ArrangePanel from '../../src/components/score/studio/ArrangePanel.vue'
import HitPanel from '../../src/components/score/studio/HitPanel.vue'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import { DEFAULT_ARRANGE_OPTS, useVideoScoreStore } from '../../src/stores/videoScore'
import type { Arrangement, ArrangementReport } from '../../src/api/videoScore'
import { band, mountWith, rowsOf, textOutsideDetails, RAW_ID } from './helpers'

type Fx = { _provenance: string; arrangement: Arrangement; export_gate: { unresolved_mandatory: Array<{ hit_id: string }> } }
const load = (n: '030s' | '060s') => JSON.parse(readFileSync(join(process.cwd(), 'tests', 'fixtures', `wp27_cluster_${n}.json`), 'utf8')) as Fx
const f60 = load('060s'), f30 = load('030s')
const rep60 = f60.arrangement.report as ArrangementReport, rep30 = f30.arrangement.report as ArrangementReport
const BANGLA = /[ঀ-৿]/

const panel = (rep: ArrangementReport, over: Record<string, unknown> = {}) => ({ clusters: rep.clusters, freeze: rep.class_freeze, policy: rep.cluster_policy, pending: {}, busy: false, ...over })

describe('fixtures are real live reports', () => {
  it('carry the provenance note and the current API shape', () => {
    expect(f60._provenance).toMatch(/REAL-LIVE-REPORT/)
    expect(f30._provenance).toMatch(/SYNTHETIC/)
    expect(rep60.clusters!.length).toBe(2)
    expect(rep30.clusters!.length).toBe(0)
    expect(rep60.aggregates!.backend_verifier_disagreements).toBeNull()
  })
})

describe('ClusterPanel (60 s real report)', () => {
  it('shows each cluster: cue, span, gaps against a 16th note, accent cap, chosen treatment and why', () => {
    const w = mountWith(ClusterPanel, panel(rep60))
    const arts = w.findAll('article[data-cluster]')
    expect(arts.length).toBe(2)
    const a = arts[0].text()
    expect(a).toContain('Cue 1')
    expect(a).toContain('Span 2000 ms over 10 cuts (10 mandatory, 0 preferred)')
    expect(a).toMatch(/\d+ of 9 gaps are shorter than a 16th note \(174\.4 ms at 86 bpm\); the smallest is 160 ms/)
    expect(arts[0].findAll('[data-testid="gaps"] li').length).toBe(9)
    expect(a).toContain('Accent cap: at most 3 accents at 698 ms spacing or more, so 10 mandatory cuts cannot all carry their own accent')
    expect(arts[0].find('[data-testid="treatment-info"]').text()).toContain('Individual accents')
    expect(arts[0].find('[data-testid="treatment-info"]').text()).toContain('More mandatory cuts than the accent cap allows')
    expect(arts[0].find('[data-testid="treatment-info"]').text()).toContain('Chosen before generation')
    expect(arts[0].find('[data-testid="measured-line"]').text()).toBe('Measured in this run (Individual accents): 6 of 10 mandatory cuts honoured.')
    expect(arts[1].find('[data-testid="measured-line"]').text()).toContain('5 of 9')
    expect(arts[0].text()).toContain('Owner decision required')
  })

  it('lists the unresolved mandatory hits of the cluster with a translated reason, and the underlying reason of hit-023', () => {
    const w = mountWith(ClusterPanel, panel(rep60))
    const arts = w.findAll('article[data-cluster]')
    expect(arts[0].find('[data-testid="unresolved-title"]').text()).toBe('Unresolved mandatory hits in this cluster (4)')
    expect(arts[0].findAll('[data-testid="unresolved-list"] li').map((l) => l.attributes('data-hit'))).toEqual(['hit-004', 'hit-006', 'hit-009', 'hit-010'])
    expect(arts[1].findAll('[data-testid="unresolved-list"] li').map((l) => l.attributes('data-hit'))).toEqual(['hit-020', 'hit-021', 'hit-023', 'hit-026'])
    const h23 = arts[1].find('li[data-hit="hit-023"]').text()
    expect(h23).toContain('dense burst of cuts')
    expect(h23).toContain('Too many accents already sit near this hit') // underlying ACCENT_DENSITY_CAP
    expect(h23).toContain('Suggested action')
  })

  it('shows all owner options with their costs from the report; C is owner only', () => {
    const w = mountWith(ClusterPanel, panel(rep60))
    const art = w.find('article[data-cluster]')
    const ids = art.findAll('[data-option]').map((o) => o.attributes('data-option'))
    expect(ids).toEqual(['A', 'B', 'C', 'D', 'DEFAULT'])
    expect(art.find('[data-option="A"]').text()).toContain('Expected accent points: 2 of 10 mandatory. GPU calls: 0.')
    expect(art.find('[data-option="B"]').text()).toContain('Accents possible: 3 of 10 mandatory. GPU calls: 0.')
    expect(art.find('[data-option="C"]').text()).toContain('Needs one new run')
    expect(art.find('[data-option="C"]').text()).toContain('Option C is owner-only')
    expect(art.find('[data-option="D"]').text()).toContain('Coverage unchanged')
    expect(art.find('[data-option="DEFAULT"]').text()).toContain('Export stays blocked')
    expect(art.find('[data-option="A"] input').exists()).toBe(true)
    expect(art.find('[data-option="C"] input').exists()).toBe(false)
    expect(art.find('[data-option="D"] input').exists()).toBe(false)
  })

  it('shows the frozen-class fingerprint and the post-check, and states that demotion is an owner-only cue-sheet action', () => {
    const w = mountWith(ClusterPanel, panel(rep60))
    const fz = w.find('[data-testid="freeze-panel"]')
    expect(fz.text()).toContain('Mandatory, preferred and optional classes were fixed before generation (27 mandatory, 7 preferred, 0 optional)')
    expect(fz.find('[data-testid="freeze-check"]').text()).toBe('Checked after generation: no class changed (34 hits compared).')
    expect(fz.text()).toContain(rep60.class_freeze!.sha256) // inside the technical-details disclosure
    expect(fz.find('[data-testid="owner-only-note"]').text()).toMatch(/done by you in the cue sheet .* before a new run\. No button here and no code changes a class/)
  })

  it('flags a failed class post-check as a defect', () => {
    const bad = { ...rep60.class_freeze!, post_check: { ...rep60.class_freeze!.post_check!, ok: false, mismatches: [{}, {}] } }
    const w = mountWith(ClusterPanel, panel(rep60, { freeze: bad }))
    expect(w.find('[data-testid="freeze-check"]').text()).toContain('2 class mismatch(es). This is a defect')
    expect(w.find('[data-testid="freeze-check"]').attributes('role')).toBe('alert')
  })

  it('no control can change a hit class: only radios (treatment) and a details disclosure exist, and no button', () => {
    const w = mountWith(ClusterPanel, panel(rep60))
    expect(w.findAll('button').every((b) => b.attributes('data-testid') === 'reason-help-btn')).toBe(true) // only the read-only help disclosures
    expect(w.findAll('select').length).toBe(0)
    expect(w.findAll('input').every((i) => i.attributes('type') === 'radio')).toBe(true)
    expect(w.emitted('select')).toBeUndefined()
  })

  it('selecting A or B emits the treatment for the next run; "keep" clears it; it is keyboard operable (native radios in a fieldset)', async () => {
    const w = mountWith(ClusterPanel, panel(rep60))
    const id = rep60.clusters![0].cluster_id
    expect(w.find('fieldset legend').exists()).toBe(true)
    await w.find('article[data-cluster] [data-testid="opt-A"]').setValue(true)
    expect(w.emitted('select')![0]).toEqual([id, 'CONTINUOUS_PHRASE'])
    await w.find('article[data-cluster] [data-testid="opt-B"]').setValue(true)
    expect(w.emitted('select')![1]).toEqual([id, 'INDIVIDUAL_ACCENTS'])
    await w.find('article[data-cluster] [data-testid="opt-keep"]').setValue(true)
    expect(w.emitted('select')![2]).toEqual([id, null])
    const r = w.find('[data-testid="opt-A"]').element as HTMLInputElement
    expect(r.name).toBe(`vs-ct-${id}`)
    expect(r.tabIndex).toBe(0)
  })

  it('a pending treatment is shown as such and says no class and no current result changes; busy disables the group', async () => {
    const id = rep60.clusters![0].cluster_id
    const w = mountWith(ClusterPanel, panel(rep60, { pending: { [id]: 'CONTINUOUS_PHRASE' } }))
    const art = w.find('article[data-cluster]')
    expect((art.find('[data-testid="opt-A"]').element as HTMLInputElement).checked).toBe(true)
    expect(art.find('[data-testid="pending-line"]').text()).toContain('Pending for the next run: Continuous phrase. This changes the arrange request only; it changes no hit class')
    expect(w.findAll('article[data-cluster]')[1].find('[data-testid="pending-line"]').text()).toContain('No treatment is pending')
    const busy = mountWith(ClusterPanel, panel(rep60, { busy: true }))
    expect(busy.find('fieldset').attributes('disabled')).toBeDefined()
  })

  it('30 s report without clusters shows the empty state and still shows the frozen classes', () => {
    const w = mountWith(ClusterPanel, panel(rep30))
    expect(w.find('[data-testid="cluster-none"]').text()).toBe('This report has no dense-cut cluster.')
    expect(w.find('[data-testid="freeze-panel"]').text()).toContain('4 mandatory, 6 preferred')
  })

  it('a report without a freeze record says so; an unknown role / rule code uses the generic sentence and no raw id', () => {
    const odd = JSON.parse(JSON.stringify(rep60)) as ArrangementReport
    odd.clusters![0].rule = 'R9_FUTURE_RULE'; odd.clusters![0].members[0].role = 'FUTURE_ROLE'
    const w = mountWith(ClusterPanel, panel(odd, { freeze: null }))
    expect(w.find('[data-testid="freeze-panel"]').text()).toContain('no frozen-class record')
    expect(textOutsideDetails(w.element)).not.toMatch(/R9_FUTURE_RULE|FUTURE_ROLE/)
    expect(w.text()).toContain('An unrecognised value was reported by the backend.')
  })

  it('English and Bangla show no raw internal identifier outside technical details', () => {
    for (const loc of ['en', 'bn'] as const) {
      const w = mountWith(ClusterPanel, panel(rep60), loc)
      expect(textOutsideDetails(w.element)).not.toMatch(RAW_ID)
    }
  })

  it('Bangla renders Bangla labels for the panel, the options and the reasons', () => {
    const w = mountWith(ClusterPanel, panel(rep60), 'bn')
    const a = w.find('article[data-cluster]').text()
    expect(a).toMatch(BANGLA)
    expect(a).not.toContain('Individual accents')
    expect(a).not.toContain('Owner decision')
    expect(w.find('[data-testid="owner-only-note"]').text()).toMatch(BANGLA)
    expect(w.find('[data-option="A"]').text()).toContain(bn.scoreStudio.cluster.opt.A.title)
    expect(w.find('li[data-hit="hit-004"]').text()).toContain(bn.scoreStudio.hits.reason.CLUSTER_TREATMENT_REQUIRED)
  })
})

describe('MetricsPanel (separate metrics)', () => {
  const dd = (w: ReturnType<typeof mountWith>, id: string) => w.find(`[data-testid="${id}"]`)
  it('shows six separate figures from the 60 s report and never one combined number', () => {
    const w = mountWith(MetricsPanel, { aggregates: rep60.aggregates, hitTimes: {} })
    expect(dd(w, 'm-mandatory').text()).toContain('18 of 27 (66.7 %)')
    expect(dd(w, 'm-eligible').text()).toContain('25 of 34 (73.5 %)')
    expect(dd(w, 'm-median').text()).toContain('0.75 ms')
    expect(dd(w, 'm-median').text()).toContain('verified events only')
    expect(dd(w, 'm-max').text()).toContain('33.38 ms')
    expect(dd(w, 'm-max').text()).toContain('counted under missing events')
    expect(dd(w, 'm-missing').text()).toContain('9 mandatory, 9 in total')
    expect(dd(w, 'm-missing').text()).toContain('Missing: #4, #6, #9, #10, #20, #21, #23, #26, #27')
    expect(w.findAll('dl > div').length).toBe(6)
    expect(w.text()).toContain('A good median error does not offset missing events.')
    expect(w.find('[data-testid="metrics-note"]').attributes('role')).toBe('note')
  })

  it('a null disagreement count is "not measured", never zero; a number (including 0) is shown as a number', () => {
    const w = mountWith(MetricsPanel, { aggregates: rep60.aggregates })
    expect(dd(w, 'm-disagree').text()).toContain('not measured')
    expect(dd(w, 'm-disagree').text()).not.toMatch(/\b0 disagreement/)
    expect(dd(w, 'm-disagree').text()).toContain('Filled in only by the independent verifier')
    const zero = mountWith(MetricsPanel, { aggregates: { ...rep60.aggregates, backend_verifier_disagreements: 0, backend_verifier_disagreement_ids: [] } })
    expect(dd(zero, 'm-disagree').text()).toContain('0 disagreement(s)')
    const two = mountWith(MetricsPanel, { aggregates: { ...rep60.aggregates, backend_verifier_disagreements: 2, verifier_finds_event_backend_not_honoured: ['hit-010', 'hit-015'] } })
    expect(dd(two, 'm-disagree').text()).toContain('2 disagreement(s)')
    expect(dd(two, 'm-disagree').text()).toContain('2 event(s) the verifier finds but the backend did not honour')
  })

  it('missing fields are "not measured", acceptance targets are listed as targets, null listening approval is not measured', () => {
    const w = mountWith(MetricsPanel, { aggregates: { mandatory_total: 4 } })
    expect(dd(w, 'm-median').text()).toContain('not measured')
    expect(dd(w, 'm-missing').text()).toContain('not measured')
    const full = mountWith(MetricsPanel, { aggregates: rep60.aggregates })
    expect(full.find('[data-acc="mandatory_coverage_100pct"]').text()).toBe('Mandatory coverage is 100 %: not met')
    expect(full.find('[data-acc="listening_approval"]').text()).toBe('Listening approval: not measured')
    expect(full.find('[data-acc="zero_backend_verifier_disagreements"]').text()).toContain('not measured')
    expect(full.text()).toContain('Acceptance targets (not results)')
  })

  it('30 s report: the legacy and the new fields give the same separate figures', () => {
    const w = mountWith(MetricsPanel, { aggregates: rep30.aggregates })
    expect(dd(w, 'm-mandatory').text()).toContain('4 of 4 (100 %)')
    expect(dd(w, 'm-eligible').text()).toContain('of 10')
    expect(dd(w, 'm-missing').text()).toContain('0 mandatory, 1 in total')
  })

  it('Bangla and English contain no raw identifier; Bangla is Bangla', () => {
    for (const loc of ['en', 'bn'] as const) {
      const w = mountWith(MetricsPanel, { aggregates: rep60.aggregates }, loc)
      expect(textOutsideDetails(w.element)).not.toMatch(RAW_ID)
      if (loc === 'bn') {
        expect(w.text()).toMatch(BANGLA)
        expect(dd(w, 'm-disagree').text()).toContain(bn.scoreStudio.metrics.notMeasured)
        expect(w.text()).toContain(bn.scoreStudio.metrics.offset)
      }
    }
  })

  it('an unknown acceptance key falls back to the generic sentence', () => {
    const w = mountWith(MetricsPanel, { aggregates: { ...rep60.aggregates, acceptance: { future_check: true } } })
    expect(w.text()).toContain('An unrecognised value was reported by the backend.')
    expect(textOutsideDetails(w.element)).not.toContain('future_check')
  })
})

const NEW_CODES = ['TRIAGED_LOW_SUCCESS', 'CLUSTER_TREATMENT_REQUIRED', 'REGEN_YIELD_LOW', 'NOT_CONFIRMED_ON_FINAL_MIX', 'ACCENT_SUB_BAND_ONLY', 'ACCENT_NOT_ABOVE_RECENT_MUSIC', 'ACCENT_BELOW_MUSIC',
  'CLUSTER_OVER_DENSITY_CAP', 'CLUSTER_PHRASE_MEMBER', 'NO_ENERGY_STEP', 'NO_FLUX_PEAK', 'DETECTOR_DISAGREEMENT', 'INAUDIBLE', 'EDGE', 'GRID_CONFIDENCE_TOO_LOW', 'GRID_NOT_FOUND', 'GRID_TOO_SHORT', 'TEMPO_AMBIGUOUS',
  'METER_UNSUPPORTED', 'GRID_IRREGULAR_AT_SPLICE', 'DECLARED_GRID_NOT_ALLOWED', 'SILENT_TAKE', 'BAR_OUT_OF_RANGE', 'INSUFFICIENT_CONTEXT', 'TARGET_UNREACHABLE', 'INVALID_ARGUMENT']

describe('reason help', () => {
  it('every new code has a label, a tooltip and a suggested action in English and Bangla', () => {
    for (const code of NEW_CODES) for (const [name, m] of [['en', en], ['bn', bn]] as const) {
      const h = (m as typeof en).scoreStudio.hits as Record<string, Record<string, string>>
      for (const fam of ['reason', 'reasonTip', 'reasonAction']) expect(h[fam][code], `${name} ${fam} ${code}`).toBeTruthy()
    }
  })
  it('the backend reason codes of arrange/*.py that existed in the report are all labelled', () => {
    const reasons = new Set<string>()
    const walk = (o: unknown) => { if (o && typeof o === 'object') for (const [k, v] of Object.entries(o)) { if ((k === 'reason' || k === 'reason_code' || k === 'underlying_reason') && typeof v === 'string') reasons.add(v); walk(v) } }
    walk(rep60); walk(rep30)
    for (const r of reasons) expect((en.scoreStudio.hits.reason as Record<string, string>)[r], r).toBeTruthy()
  })
  it('the help is a keyboard-operable disclosure with the tooltip as title; the action is visible; Escape closes', async () => {
    const w = mountWith(ReasonHelp, { code: 'ACCENT_SUB_BAND_ONLY' })
    const b = w.find('[data-testid="reason-help-btn"]')
    expect(b.element.tagName).toBe('BUTTON')
    expect(b.attributes('type')).toBe('button')
    expect(b.attributes('aria-label')).toBe('What does this mean?')
    expect(b.attributes('title')).toContain('below about 150 Hz')
    expect(b.attributes('aria-expanded')).toBe('false')
    expect(w.find('[data-testid="reason-tip"]').attributes('hidden')).toBeDefined()
    expect(b.attributes('aria-controls')).toBe(w.find('[data-testid="reason-tip"]').attributes('id'))
    await b.trigger('click')
    expect(b.attributes('aria-expanded')).toBe('true')
    expect(w.find('[data-testid="reason-tip"]').attributes('hidden')).toBeUndefined()
    await b.trigger('keydown', { key: 'Escape' })
    expect(b.attributes('aria-expanded')).toBe('false')
    expect(w.find('[data-testid="reason-action"]').text()).toContain('Suggested action: Request a correction with a different accent kind')
  })
  it('an unknown code renders nothing, and Bangla renders Bangla', () => {
    expect(mountWith(ReasonHelp, { code: 'SOMETHING_NEW' }).html()).not.toContain('button')
    const w = mountWith(ReasonHelp, { code: 'TRIAGED_LOW_SUCCESS' }, 'bn')
    expect(w.find('[data-testid="reason-action"]').text()).toContain(bn.scoreStudio.hits.reasonAction.TRIAGED_LOW_SUCCESS)
    expect(w.find('[data-testid="reason-help-btn"]').attributes('aria-label')).toBe(bn.scoreStudio.hits.whatMeans)
  })
  it('HitPanel shows the plain-language reason, the suggested action and the underlying reason for a cluster hit (en and bn)', () => {
    const a = f60.arrangement
    for (const loc of ['en', 'bn'] as const) {
      const rows = rowsOf(a)
      const row = rows.find((r) => r.hit.id === 'hit-023')!
      const w = mountWith(HitPanel, { rows, band, selectedId: row.hit.id, busy: false, correction: null, arrangement: 'ok', mode: 'precision' }, loc)
      const t = textOutsideDetails(w.element)
      expect(t).not.toMatch(RAW_ID)
      expect(w.find('[data-testid="reason-action"]').exists()).toBe(true)
      expect(w.text()).toContain(((loc === 'en' ? en : bn) as typeof en).scoreStudio.hits.reason.CLUSTER_TREATMENT_REQUIRED)
      expect(w.text()).toContain(((loc === 'en' ? en : bn) as typeof en).scoreStudio.hits.reason.ACCENT_DENSITY_CAP)
    }
  })
})

describe('cluster_treatments parameter', () => {
  it('the store records a chosen treatment for the next run and clears it; it never touches hit classes', () => {
    setActivePinia(createPinia())
    const s = useVideoScoreStore()
    s.setClusterTreatment('c1', 'CONTINUOUS_PHRASE')
    s.setClusterTreatment('c2', 'INDIVIDUAL_ACCENTS')
    expect(s.arrangeOpts.cluster_treatments).toEqual({ c1: 'CONTINUOUS_PHRASE', c2: 'INDIVIDUAL_ACCENTS' })
    s.setClusterTreatment('c1', null)
    expect(s.arrangeOpts.cluster_treatments).toEqual({ c2: 'INDIVIDUAL_ACCENTS' })
    expect(s.arrangeOpts.generate).toBe(DEFAULT_ARRANGE_OPTS.generate)
  })
  it('ArrangePanel sends the pending cluster_treatments in the arrange request, and nothing when none is pending', async () => {
    const base = { projectId: 'p1', mode: 'precision', busy: false, planning: false, preflight: null, preflightCurrent: true, job: null, rec: null, gate: null, gpu: null, accent: null, refused: null, available: 'ok', hitTimes: {} }
    const w = mountWith(ArrangePanel, { ...base, opts: { ...DEFAULT_ARRANGE_OPTS, cluster_treatments: { 'cue-001.cluster.hit-002..hit-011': 'CONTINUOUS_PHRASE' } } })
    await w.findAll('button').find((b) => b.text() === 'Arrange')!.trigger('click')
    expect(w.emitted('arrange')![0][0]).toMatchObject({ cluster_treatments: { 'cue-001.cluster.hit-002..hit-011': 'CONTINUOUS_PHRASE' } })
    const n = mountWith(ArrangePanel, { ...base, opts: { ...DEFAULT_ARRANGE_OPTS } })
    await n.findAll('button').find((b) => b.text() === 'Arrange')!.trigger('click')
    expect(Object.keys(n.emitted('arrange')![0][0] as object)).not.toContain('cluster_treatments')
  })
})
