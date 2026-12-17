import { mount } from '@vue/test-utils'
import type { Component } from 'vue'
import { createI18n } from 'vue-i18n'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import { arrangementToSyncReport, hitRows, toleranceBand } from '../../src/components/score/studio/studioHits'
import type { Arrangement, CueSheet, HitPoint } from '../../src/api/videoScore'

export function i18n(locale: 'en' | 'bn' = 'en') {
  return createI18n({ legacy: false, locale, fallbackLocale: 'en', messages: { en, bn } as never, missingWarn: false, fallbackWarn: false })
}
export function mountWith<T extends Component>(c: T, props: Record<string, unknown> = {}, locale: 'en' | 'bn' = 'en', opts: Record<string, unknown> = {}) {
  return mount(c as never, { props, global: { plugins: [i18n(locale)] }, attachTo: document.body, ...opts })
}
export type Fx = { _provenance: string; arrangement: Arrangement; export_gate: { unresolved_mandatory: Array<Record<string, unknown>>; arrangement_id: string } }
export const loadFx = (n: '030s' | '060s') => JSON.parse(readFileSync(join(process.cwd(), 'tests', 'fixtures', `wp24_precision_${n}.json`), 'utf8')) as Fx
export const sheetOf = (a: Arrangement, dur = 60_000_000): CueSheet => ({
  video_id: 'v', duration_us: dur, fps: '25/1', cues: [], target_curve_ref: null, global: {},
  hit_points: a.report.hits.map((h): HitPoint => ({ id: h.hit_id, cue_id: h.cue_id ?? 'c', target_us: h.target_us, kind: (h.kind ?? 'cut') as HitPoint['kind'], weight: 0.5, tolerance_ms: h.tolerance_ms ?? 40, snap: 'beat', achieved_us: null, error_ms: null, hit_class: h.hit_class })),
})
export const band = toleranceBand('25/1')
export const rowsOf = (a: Arrangement) => hitRows(sheetOf(a), arrangementToSyncReport(a), band, '25/1')
/** Visible text of an element with every <details> (technical-details disclosure) removed. */
export function textOutsideDetails(el: Element): string {
  const c = el.cloneNode(true) as Element
  c.querySelectorAll('details').forEach((d) => d.remove())
  return c.textContent ?? ''
}
/** A SCREAMING_SNAKE internal identifier (BAR_EDIT_INFEASIBLE, PLACED_NOT_VERIFIED ...). */
export const RAW_ID = /\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b/
