// Score Studio hit-point logic (pure, testable): joins the cue sheet's hits (class source of truth) with a MEASURED sync
// report, derives honoured / unresolved state, error in ms and frames against the tolerance band, coverage numbers and
// the before/after comparison. Nothing here estimates: a hit with no measurement stays "unmeasured", never a number.
import type { AccentTrial, Arrangement, ArrangeAttempt, ChanceLevel, CueReport, CueSheet, GridFacts, MixConfirmation, ExportGateInfo, HitClass, HitOutcome, HitPoint, ReportAlternative, ScoringConfigView, SyncHit, SyncReport, UnresolvedMandatory } from '../../../api/videoScore'

export const HIT_CLASSES: readonly HitClass[] = ['mandatory', 'preferred', 'optional'] as const
const RANK: Record<HitClass, number> = { mandatory: 2, preferred: 1, optional: 0 }

/** Lowering a mandatory hit (to preferred or optional) is a decision that needs an explicit confirmation. */
export function isLowering(from: HitClass | undefined, to: HitClass): boolean {
  return from === 'mandatory' && RANK[to] < RANK.mandatory
}
export const classRank = (c: HitClass | null | undefined): number => (c ? RANK[c] : -1)

// ---- tolerance band ----
/** Frame duration in ms from a "num/den" fps string; null when the string is empty or unusable. */
export function frameMs(fps: string | undefined | null): number | null {
  const m = /^\s*(\d+(?:\.\d+)?)\s*(?:\/\s*(\d+(?:\.\d+)?))?\s*$/.exec(fps ?? '')
  if (!m) return null
  const num = Number(m[1]), den = m[2] === undefined ? 1 : Number(m[2])
  if (!(num > 0) || !(den > 0)) return null
  return (1000 * den) / num
}
export interface Band { ms: number; frameMs: number | null; /** false when the fps is unknown and the 40 ms cap alone applies */ frameKnown: boolean }
/** Precision mandatory tolerance: min(40 ms, 1 frame) (docs/VID_PRECISION_DESIGN.md 2.2). */
export function toleranceBand(fps: string | undefined | null, capMs = 40): Band {
  const f = frameMs(fps)
  return { ms: f === null ? capMs : Math.min(capMs, f), frameMs: f, frameKnown: f !== null }
}
/** Signed error in frames (one decimal), null when there is no measured error or no frame rate. */
export function errorFrames(errorMs: number | null | undefined, fps: string | undefined | null): number | null {
  const f = frameMs(fps)
  if (errorMs === null || errorMs === undefined || f === null) return null
  return Math.round((errorMs / f) * 10) / 10
}

// ---- state ----
/** 'placed' = WP-24 PLACED_NOT_VERIFIED: an event or accent is there but the mix criterion did not confirm it. It is NOT honoured. */
export type HitState = 'honoured' | 'placed' | 'unresolved' | 'excluded' | 'accepted' | 'unmeasured'

const EXCLUDED_REASONS = new Set(['MODE_EXCLUDED', 'EXCLUDED_BY_MODE'])
/** Map a backend status / reason onto the four honest UI states. Unknown or absent status is "unmeasured", never honoured. */
export function hitState(h: Pick<SyncHit, 'status' | 'reason_code'> | null | undefined): HitState {
  if (!h || !h.status) return 'unmeasured'
  if (h.status === 'HONOURED') return 'honoured'
  if (h.status === 'USER_ACCEPTED_UNRESOLVED') return 'accepted'
  if (h.status === 'PLACED_NOT_VERIFIED') return 'placed'
  if (h.status === 'FREE' || h.status === 'EXCLUDED_BY_MODE' || (h.reason_code && EXCLUDED_REASONS.has(h.reason_code))) return 'excluded'
  return 'unresolved'
}

export interface HitRow {
  hit: HitPoint
  cls: HitClass | null          // null = the backend did not report a class
  report: SyncHit | null
  state: HitState
  errorMs: number | null        // signed, MEASURED
  errorFrames: number | null
  /** |error| <= the hit's own tolerance (the report's tolerance_ms, else the band); null when there is no measurement */
  withinBand: boolean | null
  reason: string
  /** Ladder step that honoured the hit (arrangement report only); null when none did or no arrangement report is loaded. */
  method: string | null
  /** Measured time of the event on the final render, microseconds; null when not measured. */
  measuredUs: number | null
  /** WP-24 mix criterion facts on the final render (null when the report carries none). */
  mix: MixConfirmation | null
}

export function hitRows(sheet: CueSheet | null, report: SyncReport | null, band: Band, fps: string | null | undefined): HitRow[] {
  if (!sheet) return []
  const byId = new Map<string, SyncHit>()
  for (const h of report?.hits ?? []) byId.set(h.hit_id, h)
  return [...sheet.hit_points]
    .sort((a, b) => a.target_us - b.target_us || a.id.localeCompare(b.id))
    .map((hit) => {
      const r = byId.get(hit.id) ?? null
      const err = r && typeof r.error_ms === 'number' ? r.error_ms : null
      return {
        hit, cls: hit.hit_class ?? null, report: r, state: hitState(r),
        errorMs: err, errorFrames: errorFrames(err, fps),
        withinBand: err === null ? null : Math.abs(err) <= (typeof r?.tolerance_ms === 'number' ? r.tolerance_ms : band.ms),
        reason: r?.reason_code || (r && r.status && r.status !== 'HONOURED' ? r.status : ''),
        method: r?.method ?? null,
        measuredUs: typeof r?.achieved_us === 'number' ? r.achieved_us : null,
        mix: r?.mix_confirmation ?? null,
      }
    })
}

// ---- coverage ----
export interface Fraction { honoured: number; total: number }
export interface Summary {
  render: string | null            // "final" | "preview" | null (not stated)
  classesReported: boolean
  mandatory: Fraction | null       // null when no hit has a class
  eligible: Fraction | null        // mandatory + preferred that are in the mode's scope (not excluded by mode)
  optional: Fraction | null
  measured: number                 // hits with a measured error
  unmeasured: number
  medianAbsMs: number | null
  p95AbsMs: number | null
  maxAbsMs: number | null
  maxMandatoryAbsMs: number | null
  unresolvedMandatory: string[]    // hit ids; accepted-unresolved and placed-not-verified are listed here (they do not count as honoured)
  placedNotVerified: string[]      // hit ids placed but not confirmed in the mix: never part of any honoured count
}

export function percentile(sorted: number[], p: number): number | null {
  if (!sorted.length) return null
  const idx = (sorted.length - 1) * p
  const lo = Math.floor(idx), hi = Math.ceil(idx)
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo)
}

export function summarize(rows: HitRow[], report: SyncReport | null): Summary {
  const classed = rows.filter((r) => r.cls !== null)
  const frac = (xs: HitRow[]): Fraction | null => (xs.length ? { honoured: xs.filter((r) => r.state === 'honoured').length, total: xs.length } : null)
  // Mandatory hits are never dropped from the denominator, even when the mode excluded them (that would be a silent removal).
  const mand = classed.filter((r) => r.cls === 'mandatory')
  const elig = classed.filter((r) => (r.cls === 'mandatory' || r.cls === 'preferred') && (r.cls === 'mandatory' || r.state !== 'excluded'))
  const opt = classed.filter((r) => r.cls === 'optional')
  const errs = rows.filter((r) => r.errorMs !== null).map((r) => Math.abs(r.errorMs as number)).sort((a, b) => a - b)
  const mErrs = mand.filter((r) => r.errorMs !== null).map((r) => Math.abs(r.errorMs as number))
  return {
    render: typeof report?.render === 'string' ? report.render : null,
    classesReported: classed.length > 0,
    mandatory: frac(mand), eligible: frac(elig), optional: frac(opt),
    measured: errs.length, unmeasured: rows.length - errs.length,
    medianAbsMs: percentile(errs, 0.5), p95AbsMs: percentile(errs, 0.95), maxAbsMs: errs.length ? errs[errs.length - 1] : null,
    maxMandatoryAbsMs: mErrs.length ? Math.max(...mErrs) : null,
    unresolvedMandatory: mand.filter((r) => r.state !== 'honoured').map((r) => r.hit.id),
    placedNotVerified: rows.filter((r) => r.state === 'placed').map((r) => r.hit.id),
  }
}

// ---- engineering targets (design 10), shown next to the measured numbers; never a verdict ----
export interface TargetCheck { key: 'mandatory' | 'eligible' | 'median' | 'maxMandatory'; met: boolean | null }
export function targetChecks(s: Summary, band: Band): TargetCheck[] {
  const full = (f: Fraction | null): boolean | null => (f ? f.honoured === f.total : null)
  return [
    { key: 'mandatory', met: full(s.mandatory) },
    { key: 'eligible', met: s.eligible ? s.eligible.honoured / s.eligible.total >= 0.95 : null },
    { key: 'median', met: s.medianAbsMs === null ? null : s.medianAbsMs <= 10 },
    { key: 'maxMandatory', met: s.maxMandatoryAbsMs === null ? null : s.maxMandatoryAbsMs <= band.ms },
  ]
}

// ---- before / after ----
export type Change = 'improved' | 'worse' | 'same' | 'resolved' | 'lost' | 'unmeasured'
export interface CompareRow {
  hitId: string
  cls: HitClass | null
  targetUs: number
  before: { state: HitState; errorMs: number | null }
  after: { state: HitState; errorMs: number | null }
  change: Change
}
export interface Compare { rows: CompareRow[]; before: Summary; after: Summary; sameConfig: boolean | null; sameRender: boolean }

export function compareReports(sheet: CueSheet | null, before: SyncReport, after: SyncReport, band: Band, fps: string | null | undefined): Compare {
  const rb = hitRows(sheet, before, band, fps), ra = hitRows(sheet, after, band, fps)
  const aBy = new Map(ra.map((r) => [r.hit.id, r]))
  const rows: CompareRow[] = rb.map((b) => {
    const a = aBy.get(b.hit.id) ?? b
    let change: Change
    if (b.errorMs === null && a.errorMs === null && b.state === a.state) change = 'unmeasured'
    else if (b.state !== 'honoured' && a.state === 'honoured') change = 'resolved'
    else if (b.state === 'honoured' && a.state !== 'honoured') change = 'lost'
    else if (b.errorMs !== null && a.errorMs !== null) {
      const d = Math.abs(a.errorMs) - Math.abs(b.errorMs)
      change = Math.abs(d) < 0.5 ? 'same' : d < 0 ? 'improved' : 'worse'
    } else change = 'unmeasured'
    return { hitId: b.hit.id, cls: b.cls, targetUs: b.hit.target_us, before: { state: b.state, errorMs: b.errorMs }, after: { state: a.state, errorMs: a.errorMs }, change }
  })
  const hb = before.policy?.config_hash, ha = after.policy?.config_hash
  return {
    rows, before: summarize(rb, before), after: summarize(ra, after),
    sameConfig: typeof hb === 'string' && typeof ha === 'string' ? hb === ha : null,
    sameRender: (before.render ?? null) === (after.render ?? null),
  }
}

// ---- stretch policy ----
export interface PolicyRow { mode: string; stretchPct: number; slewPct: number; barEdits: number; minConfidence: number; status: string; pendingOwner: boolean }
/** Rows of the per-mode policy from GET /scoring-config. Percentages are exact decimals of the configured fractions. */
export function policyRows(cfg: ScoringConfigView | null): PolicyRow[] {
  if (!cfg) return []
  const pending = new Set(cfg.pending_owner_approval ?? [])
  return (['emotional', 'scene_sync', 'precision'] as const).filter((m) => cfg.config.modes?.[m]).map((m) => {
    const p = cfg.config.modes[m]
    return {
      mode: m, stretchPct: Math.round(p.stretch_limit * 10000) / 100, slewPct: Math.round(p.slew_limit * 10000) / 100,
      barEdits: p.max_bar_edits, minConfidence: p.min_hit_confidence, status: p.stretch_limit_status,
      pendingOwner: pending.has(`${m}.stretch_limit`) || p.stretch_limit_status === 'PENDING_OWNER_APPROVAL',
    }
  })
}

// ---- export gate ----
/** Hit ids of unresolved mandatory hits named by a 409 ARRANGEMENT_CONFLICT body, or null when the body does not say. */
export function conflictHitIds(details: unknown): string[] | null {
  const d = details as Record<string, unknown> | null
  if (!d || typeof d !== 'object') return null
  const inner = ((d.error as Record<string, unknown> | undefined)?.details ?? d.details) as Record<string, unknown> | undefined
  for (const k of ['unresolved_mandatory', 'unresolved', 'hit_ids', 'hits']) {
    const v = (d as Record<string, unknown>)[k] ?? inner?.[k]
    if (Array.isArray(v)) return v.map((x) => (typeof x === 'string' ? x : String((x as { hit_id?: string; id?: string })?.hit_id ?? (x as { id?: string })?.id ?? ''))).filter(Boolean)
  }
  return null
}

// ---- intensity overview ----
/** SVG path for a 0..1 curve in a W x H box; empty string for fewer than two samples. */
export function curvePath(values: number[] | undefined | null, w: number, h: number): string {
  if (!values || values.length < 2) return ''
  return values.map((v, i) => `${i ? 'L' : 'M'}${((i / (values.length - 1)) * w).toFixed(1)} ${((1 - Math.min(1, Math.max(0, v))) * h).toFixed(1)}`).join(' ')
}

// ---- arrangement report -> the measured-report shape the panels read ----
/** Flatten the report's alternatives (preflight conflict alternatives + arranger suggestions) into a list of labelled lines. */
export function flattenAlternatives(alts: ReportAlternative[] | undefined | null): NonNullable<SyncHit['alternatives']> {
  const out: NonNullable<SyncHit['alternatives']> = []
  for (const a of alts ?? []) {
    if (a.source === 'preflight' || Array.isArray(a.alternatives)) {
      for (const x of a.alternatives ?? []) out.push({ id: x.id ?? `${a.conflict_id ?? a.code}-${x.kind}`, code: x.kind ?? a.code, label: x.description })
    } else {
      const extra = a.strategies?.length ? ` (${a.strategies.join(', ')})` : a.to ? ` (${a.to})` : ''
      out.push({ id: `arr-${a.kind ?? out.length}`, code: a.kind, label: `${a.description ?? a.kind ?? ''}${extra}` })
    }
  }
  return out
}

function outcomeToHit(h: HitOutcome): SyncHit {
  return {
    hit_id: h.hit_id, kind: h.kind, target_us: h.target_us, target_ms: h.target_us / 1000,
    achieved_us: typeof h.measured_us === 'number' ? h.measured_us : null,
    actual_ms: typeof h.measured_us === 'number' ? h.measured_us / 1000 : null,
    error_ms: typeof h.error_ms === 'number' ? h.error_ms : null,
    error_frames: typeof h.error_frames === 'number' ? h.error_frames : null,
    status: h.status, reason_code: h.reason_code ?? undefined, detail: h.detail ?? undefined, tolerance_ms: h.tolerance_ms ?? null,
    mix_confirmation: h.mix_confirmation ?? null, nearest_event_ms: h.nearest_event_ms ?? null, wp13_within_tolerance: h.wp13_within_tolerance ?? null,
    method: h.method ?? undefined, within_tolerance: h.within_tolerance ?? null, event_confidence: h.event_confidence ?? null,
    step: h.step ?? null, attempts: h.attempts ?? [], config_hash: h.config_hash, hit_class: h.hit_class, underlying_reason: h.underlying_reason ?? undefined,
    alternatives: flattenAlternatives(h.alternatives),
  }
}

/** The arrangement's MEASURED report as a SyncReport. `render` is "final" only when the backend says it measured the
 *  final render; anything else stays unstated. Nothing is computed here. `stale` marks an older cue sheet revision. */
export function arrangementToSyncReport(a: Arrangement | null | undefined): SyncReport | null {
  const r = a?.report
  if (!a || !r || !Array.isArray(r.hits)) return null
  const reasons: Record<string, number> = {}
  for (const h of r.hits) if (h.status !== 'HONOURED' && h.reason_code) reasons[h.reason_code] = (reasons[h.reason_code] ?? 0) + 1
  return {
    hits: r.hits.map(outcomeToHit), mode: a.mode, render: r.measured_on === 'final_render' ? 'final' : undefined,
    sample_rate: r.sample_rate, fps: r.fps !== undefined ? String(r.fps) : undefined, policy: { config_hash: r.config_hash ?? a.config_hash },
    reasons, source: 'arrangement', arrangement_id: a.arrangement_id, stale: a.stale === true || a.current === false,
  }
}

/** Compact copy of a measured report for localStorage: ids, times, numbers and codes only (no media, no prompts). */
export function compactReport(r: SyncReport): SyncReport {
  return {
    mode: r.mode, render: r.render, sample_rate: r.sample_rate, fps: r.fps, policy: r.policy ? { config_hash: r.policy.config_hash } : undefined,
    reasons: r.reasons, source: r.source, arrangement_id: r.arrangement_id, stale: r.stale,
    hits: (r.hits ?? []).map((h) => ({
      hit_id: h.hit_id, kind: h.kind, target_us: h.target_us, achieved_us: h.achieved_us, error_ms: h.error_ms, error_frames: h.error_frames,
      status: h.status, reason_code: h.reason_code, tolerance_ms: h.tolerance_ms, method: h.method, hit_class: h.hit_class,
      mix_confirmation: h.mix_confirmation,
    })),
  }
}

// ---- export gate (409 body, GET /arrangement export_gate) ----
export interface GateView { arrangementId: string | null; items: UnresolvedMandatory[] | null }
/** The unresolved mandatory hits a 409 ARRANGEMENT_CONFLICT body names (top-level key per the contract; the older nested
 *  error.details shape is still read). `items` is null when the body names none. */
export function parseGateBody(body: unknown): GateView {
  const b = body as Record<string, any> | null
  const list = b?.unresolved_mandatory ?? b?.error?.details?.unresolved_mandatory
  const arrangementId = typeof b?.arrangement_id === 'string' ? b.arrangement_id : null
  if (!Array.isArray(list)) return { arrangementId, items: null }
  return { arrangementId, items: list.map((x: any): UnresolvedMandatory => (typeof x === 'string' ? { hit_id: x } : { ...x, hit_id: String(x?.hit_id ?? x?.id ?? '') })).filter((x) => x.hit_id) }
}
export const gateIsBlocking = (g: ExportGateInfo | null | undefined): boolean => g?.blocked === true

// ---- ladder step badge ----
export type LadderBadgeKind = 'NATIVE' | 'WARP' | 'BAR_EDIT' | 'ACCENT_SYNTH' | 'ACCENT_AI' | 'REPAINT' | 'PLACED' | 'UNRESOLVED' | 'EXCLUDED' | 'ACCEPTED' | 'NONE'
/** The badge of a hit: the step that honoured it, or UNRESOLVED / EXCLUDED / ACCEPTED; NONE when no arrangement report speaks about it. */
export function ladderBadge(row: Pick<HitRow, 'state' | 'method'>): LadderBadgeKind {
  if (row.state === 'honoured') {
    const m = row.method
    return m === 'NATIVE' || m === 'WARP' || m === 'BAR_EDIT' || m === 'ACCENT_SYNTH' || m === 'ACCENT_AI' || m === 'REPAINT' ? m : 'NONE'
  }
  if (row.state === 'placed') return 'PLACED'
  if (row.state === 'unresolved') return 'UNRESOLVED'
  if (row.state === 'excluded') return 'EXCLUDED'
  if (row.state === 'accepted') return 'ACCEPTED'
  return 'NONE'
}

/** Provenance text of the accent stem: AI-sliced only when the report counted ACCENT_AI hits, else the synthetic label. */
export function accentProvenance(a: Arrangement | null | undefined): 'ai' | 'synthetic' | null {
  const r = a?.report
  if (!r?.accent_layer) return null
  return (r.aggregates?.methods?.ACCENT_AI ?? 0) > 0 ? 'ai' : 'synthetic'
}

// ---- WP-24 facts: mix confirmation, accent trials, chance level, arrangement grid ----
/** Plain words for the criterion that failed (MixConfirmation.reason), as locale keys under scoreStudio.mix.why. */
export const MIX_REASONS = ['EDGE', 'NO_ENERGY_STEP', 'INAUDIBLE', 'NO_FLUX_PEAK', 'DETECTOR_DISAGREEMENT'] as const
export interface TrialGroup { kind: string; audibleKind: string | null; honoured: boolean; trials: AccentTrial[] }
/** Accent trials per candidate kind from the ACCENT_* ladder attempts of a hit (levels +2/+4/+6 dB). Never invented: only what the report lists. */
export function accentTrials(attempts: ArrangeAttempt[] | undefined | null): TrialGroup[] {
  const out: TrialGroup[] = []
  for (const a of attempts ?? []) {
    const d = a.detail
    if (!a.step.startsWith('ACCENT') || !d || typeof d === 'string' || !Array.isArray(d.trials)) continue
    out.push({ kind: String(d.accent_kind ?? '?'), audibleKind: typeof d.audible_kind === 'string' ? d.audible_kind : null, honoured: a.result === 'honoured', trials: d.trials })
  }
  return out
}
/** The kind of the accent that was placed (last ACCENT attempt that names one), or null. */
export function accentKind(attempts: ArrangeAttempt[] | undefined | null): string | null {
  let k: string | null = null
  for (const a of attempts ?? []) {
    const d = a.detail
    if (a.step.startsWith('ACCENT') && d && typeof d !== 'string' && typeof d.accent_kind === 'string' && (a.result === 'honoured' || a.result === 'placed_not_verified')) k = d.accent_kind
  }
  return k
}
export interface ChanceView { eventPct: number | null; confirmPct: number | null; toleranceMs: number | null }
const pc = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 1000) / 10 : null)
/** Chance level as percentages: confident WP-13 event at a random position, and the stricter mix criterion. */
export function chanceView(c: ChanceLevel | null | undefined): ChanceView | null {
  if (!c) return null
  const eventPct = pc(c.p_event_within_tolerance ?? c.fraction), confirmPct = pc(c.confirm?.p_confirmed_within_tolerance)
  if (eventPct === null && confirmPct === null) return null
  return { eventPct, confirmPct, toleranceMs: typeof c.tolerance_ms === 'number' ? c.tolerance_ms : null }
}
/** Coverage within 10 percentage points above the chance level (or below it) is not evidence of synchronization. */
export function nearChance(coveragePct: number | null | undefined, c: ChanceView | null): boolean {
  if (coveragePct == null || !c) return false
  const ref = [c.eventPct, c.confirmPct].filter((x): x is number => x !== null)
  return ref.length > 0 && ref.some((r) => coveragePct <= r + 10)
}
export interface GridRow { cueId: string; facts: GridFacts; driftPct: number | null; refusal: string | null; editable: boolean }
export function gridRows(cues: CueReport[] | undefined | null): GridRow[] {
  return (cues ?? []).filter((c) => c.grid_facts).map((c) => {
    const f = c.grid_facts as GridFacts
    return { cueId: c.cue_id, facts: f, driftPct: typeof f.drift_pct === 'number' ? f.drift_pct : null, refusal: f.refusal ?? null, editable: f.editable === true }
  })
}
/** The BAR_EDIT_INFEASIBLE facts (gap to the nearest honoured neighbour vs one bar) of a hit's BAR_EDIT attempt, when listed. */
export interface GridRefusalFacts { refusal: string; bpmMeasured: number | null; genBpm: number | null; driftPct: number | null }
/** The grid refusal of a hit's BAR_EDIT attempt (tempo ambiguous / low confidence), when listed. */
export function gridRefusalFacts(attempts: ArrangeAttempt[] | undefined | null): GridRefusalFacts | null {
  for (const a of attempts ?? []) {
    const d = a.detail
    if (a.step === 'BAR_EDIT' && d && typeof d !== 'string' && typeof d.grid_refusal === 'string') {
      const n = (v: unknown) => (typeof v === 'number' ? v : null)
      return { refusal: d.grid_refusal, bpmMeasured: n(d.bpm_measured), genBpm: n(d.gen_bpm), driftPct: n(d.drift_pct) }
    }
  }
  return null
}
export function barEditFacts(attempts: ArrangeAttempt[] | undefined | null): { gapMs: number; barMs: number } | null {
  for (const a of attempts ?? []) {
    const d = a.detail
    if (a.step === 'BAR_EDIT' && d && typeof d !== 'string' && typeof d.gap_ms === 'number' && typeof d.bar_ms === 'number') return { gapMs: d.gap_ms, barMs: d.bar_ms }
  }
  return null
}

/** The after-generation class check: 'bad' when the backend says not ok, the pre/post fingerprints differ, or a frozen hit has no report row. */
export function classFreezeState(f: { sha256?: string; post_check?: { ok?: boolean; sha256_pre?: string; sha256_post?: string; frozen_hits_without_report_row?: string[] } } | null | undefined): 'none' | 'ok' | 'bad' {
  const pc = f?.post_check
  if (!pc) return 'none'
  if (pc.ok === false) return 'bad'
  if (pc.sha256_pre && pc.sha256_post && pc.sha256_pre !== pc.sha256_post) return 'bad'
  if ((pc.frozen_hits_without_report_row?.length ?? 0) > 0) return 'bad'
  return 'ok'
}
