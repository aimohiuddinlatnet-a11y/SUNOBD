// Regressions found by the visual UI verification (qa/evidence/5090/ui/score_studio_visual/).
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import ClusterPanel from '../../src/components/score/studio/ClusterPanel.vue'
import ExportPanel from '../../src/components/score/studio/ExportPanel.vue'
import MetricsPanel from '../../src/components/score/studio/MetricsPanel.vue'
import ReasonHelp from '../../src/components/score/studio/ReasonHelp.vue'
import { classFreezeState } from '../../src/components/score/studio/studioHits'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import type { ArrangementReport } from '../../src/api/videoScore'
import { mountWith } from './helpers'

const rep = (JSON.parse(readFileSync(join(process.cwd(), 'tests', 'fixtures', 'wp27_cluster_060s.json'), 'utf8')) as { arrangement: { report: ArrangementReport } }).arrangement.report
const fz = rep.class_freeze!
const panel = (freeze: unknown) => ({ clusters: rep.clusters, freeze, policy: rep.cluster_policy, pending: {}, busy: false })

describe('class freeze state', () => {
  it('is ok only when the backend says ok, the fingerprints are equal and every frozen hit has a row', () => {
    expect(classFreezeState(fz)).toBe('ok')
    expect(classFreezeState(null)).toBe('none')
    expect(classFreezeState({ ...fz, post_check: { ...fz.post_check, ok: false } })).toBe('bad')
    expect(classFreezeState({ ...fz, post_check: { ...fz.post_check, sha256_post: 'x'.repeat(64) } })).toBe('bad')
    expect(classFreezeState({ ...fz, post_check: { ...fz.post_check, frozen_hits_without_report_row: ['hit-030'] } })).toBe('bad')
  })
  it('the cluster panel raises the alert and shows the before/after fingerprints even when the backend flag says ok', () => {
    const w = mountWith(ClusterPanel, panel({ ...fz, post_check: { ...fz.post_check, sha256_post: 'deadbeef'.repeat(8) } }))
    expect(w.find('[data-testid="freeze-check"]').attributes('role')).toBe('alert')
    expect(w.find('[data-testid="freeze-check"]').text()).toContain('does not match what was frozen')
    expect(w.find('[data-testid="freeze-compare"]').text()).toContain('different')
    const ok = mountWith(ClusterPanel, panel(fz))
    expect(ok.find('[data-testid="freeze-compare"]').text()).toContain('identical')
    expect(ok.find('[data-testid="freeze-check"]').attributes('role')).toBeUndefined()
  })
  it('the export panel shows an explicit blocked alert for a freeze violation (accepting hits does not clear it)', () => {
    const base = { capabilities: null, exportState: { status: 'idle', artifactIds: [] }, busy: false, ready: true, hasTakes: true, gate: { blocked: true, arrangement_id: 'a', unresolved_mandatory: [] } }
    const w = mountWith(ExportPanel, { ...base, freezeBad: true })
    expect(w.find('[data-testid="freeze-blocked"]').attributes('role')).toBe('alert')
    expect(w.find('[data-testid="freeze-blocked"]').text()).toContain('Export is blocked')
    expect(mountWith(ExportPanel, { ...base }).find('[data-testid="freeze-blocked"]').exists()).toBe(false)
  })
  it('the new strings exist in Bangla', () => {
    for (const k of ['freezeBadOther', 'freezeCompare', 'freezeSame', 'freezeDiff']) expect((bn as typeof en).scoreStudio.cluster[k as 'freezeBad']).toBeTruthy()
    expect((bn as typeof en).scoreStudio.export.freezeBlocked).toMatch(/[ঀ-৿]/)
  })
})

describe('reason help and metrics layout', () => {
  it('codes seen in real 60 s reports (and BAR_EDIT_INFEASIBLE) have a tooltip and a suggested action in both languages', () => {
    for (const code of ['ACCENT_DENSITY_CAP', 'ACCENT_INAUDIBLE_IN_MIX', 'VERIFY_OUT_OF_TOLERANCE', 'BAR_EDIT_INFEASIBLE']) {
      const w = mountWith(ReasonHelp, { code })
      expect(w.find('[data-testid="reason-help-btn"]').exists(), code).toBe(true)
      expect(w.find('[data-testid="reason-action"]').exists(), code).toBe(true)
      for (const m of [en, bn] as Array<typeof en>) { expect(m.scoreStudio.hits.reasonTip[code as 'MIN_GAP' ]).toBeTruthy(); expect(m.scoreStudio.hits.reasonAction[code as 'MIN_GAP']).toBeTruthy() }
    }
  })
  it('the help button sits inline after the reason text (display: contents root) and is visibly bordered', () => {
    const w = mountWith(ReasonHelp, { code: 'CLUSTER_TREATMENT_REQUIRED' })
    expect(w.classes()).toContain('contents')
    expect(w.find('[data-testid="reason-help-btn"]').classes()).toContain('border')
  })
  it('the missing-events note and the list are separated by a space', () => {
    const w = mountWith(MetricsPanel, { aggregates: rep.aggregates, hitTimes: {} })
    expect(w.find('[data-testid="m-missing"]').text()).toMatch(/event\. Missing:/)
  })
})

describe('responsive and Bangla layout regressions (source-level guards for defects seen in screenshots)', () => {
  const src = (p: string) => readFileSync(join(process.cwd(), 'src', p), 'utf8')
  it('the page grids have an explicit minmax(0,1fr) track below xl (no 600 px blow-up at 390 px) and Dense cuts spans the full width', () => {
    const page = src('views/ScoreStudioPage.vue')
    expect(page.match(/grid grid-cols-\[minmax\(0,1fr\)\]/g)!.length).toBeGreaterThanOrEqual(2)
    expect(page).toMatch(/<ClusterPanel class="xl:col-span-2"/)
    expect(page).toMatch(/<ArrangePanel v-if="ready"/)
  })
  it('scroll containers around tables are positioned so an sr-only cell cannot widen the document', () => {
    expect(src('components/score/studio/HitPanel.vue')).toContain('class="relative max-h-72 overflow-auto')
    expect(src('components/score/studio/ClusterPanel.vue')).toContain('class="relative overflow-x-auto"')
    expect(src('components/score/studio/ClusterPanel.vue')).toContain('min-w-[30rem]')
  })
  it('the footer brand block may wrap below lg and Bangla gets a taller line height', () => {
    expect(src('components/shared/AppFooter.vue')).toContain('flex max-w-full items-center gap-2 lg:shrink-0')
    expect(src('style.css')).toMatch(/html:lang\(bn\) \.text-xs \{ line-height: 1\.65; \}/)
  })
  it('technical-details summaries carry the shared focus ring', () => {
    expect(src('components/score/studio/TechDetail.vue')).toContain('FOCUS')
  })
})
