import { describe, expect, it } from 'vitest'
import { nextTick } from 'vue'
import VideoTimeline from '../../src/components/score/studio/VideoTimeline.vue'
import ArrangePanel from '../../src/components/score/studio/ArrangePanel.vue'
import ArrangementGrid from '../../src/components/score/studio/ArrangementGrid.vue'
import CreativeControls from '../../src/components/score/studio/CreativeControls.vue'
import ExportPanel from '../../src/components/score/studio/ExportPanel.vue'
import ExportGate from '../../src/components/score/studio/ExportGate.vue'
import AttestationDialog from '../../src/components/score/studio/AttestationDialog.vue'
import StatusBanner from '../../src/components/score/studio/StatusBanner.vue'
import SyncSummary from '../../src/components/score/studio/SyncSummary.vue'
import CodeText from '../../src/components/score/studio/CodeText.vue'
import HitBadge from '../../src/components/score/studio/HitBadge.vue'
import { arrangementToSyncReport, summarize, parseGateBody, chanceView } from '../../src/components/score/studio/studioHits'
import { DEFAULT_ARRANGE_OPTS } from '../../src/stores/videoScore'
import { band, loadFx, mountWith, rowsOf, sheetOf, textOutsideDetails, RAW_ID } from './helpers'

const f30 = loadFx('030s'), f60 = loadFx('060s')
const asset = { id: 'vid1', container: 'mp4', video_codec: 'h264', width: 1920, height: 1080, fps_num: 25, fps_den: 1, frame_count: 1500, duration_us: 60_000_000, vfr: false } as never
const scenes = [0, 20, 40].map((s, i) => ({ id: `s${i}`, video_id: 'v', idx: i, start_frame: s * 25, end_frame: (s + 20) * 25, start_us: s * 1e6, end_us: (s + 20) * 1e6, boundary_type: i === 0 ? 'start' : 'cut', boundary_conf: 1, vlm_emotion: null, vlm_model: 'none' })) as never
const cue = (id: string, a: number, b: number) => ({ id, idx: 0, start_us: a * 1e6, end_us: b * 1e6, scene_ids: ['s0'], title: id, role: 'build', prompt: '', tempo_bpm: null, key: null, instruments: [], intensity_start: 0.3, intensity_end: 0.6, vocal: false, lyrics: '', seed: null, locked: false, gen_status: 'done', take_id: null, take_ids: [] })

describe('VideoTimeline: video preview, audio timeline and hit-point markers', () => {
  const rows = rowsOf(f30.arrangement)
  const sheet = { ...sheetOf(f30.arrangement), cues: [cue('c1', 0, 30), cue('c2', 30, 60)] } as never
  const hitInfo = Object.fromEntries(rows.map((r) => [r.hit.id, { cls: r.cls, state: r.state }]))
  const props = { asset, scenes, dialogue: [{ start_us: 5e6, end_us: 9e6, conf: 0.9 }], cuesheet: sheet, selectedCueId: null, playheadUs: 0, heuristic: false, hitInfo }

  it('renders one marker per hit; each aria-label says kind, time, class AND state in words', () => {
    const w = mountWith(VideoTimeline, props)
    const markers = w.findAll('button[aria-label*="Hit "]')
    expect(markers.length).toBe(rows.length)
    const labels = markers.map((m) => m.attributes('aria-label')!)
    expect(labels.filter((l) => /Placed, not confirmed in the mix/.test(l)).length).toBe(rows.filter((r) => r.state === 'placed').length)
    expect(labels.every((l) => /Mandatory|Preferred|Optional|not reported/.test(l))).toBe(true)
    expect(w.text()).toContain('Hit shape: filled = mandatory')
    expect(w.find('video').exists()).toBe(true)
    expect(w.find('video').attributes('aria-label')).toBe('Video preview')
    expect(w.find('[role="slider"]').attributes('aria-label')).toMatch(/Timeline: arrow keys seek/)
  })

  it('keyboard: arrow keys on the timeline seek by 1 s (Shift 10 s); Home/End; arrows on a marker move that hit', async () => {
    const w = mountWith(VideoTimeline, { ...props, playheadUs: 5e6 })
    const slider = w.find('[role="slider"]')
    await slider.trigger('keydown', { key: 'ArrowRight' })
    expect(w.emitted('time')!.at(-1)).toEqual([6e6])
    await slider.trigger('keydown', { key: 'ArrowRight', shiftKey: true })
    expect(w.emitted('time')!.at(-1)).toEqual([15e6])
    await slider.trigger('keydown', { key: 'End' })
    expect(w.emitted('time')!.at(-1)).toEqual([60e6])
    const m = w.findAll('button[aria-label*="Hit "]')[0]
    await m.trigger('keydown', { key: 'ArrowRight' })
    expect(w.emitted('moveHit')![0][1]).toBe(rows[0].hit.target_us + 10_000)
    await m.trigger('keydown', { key: 'ArrowLeft', shiftKey: true })
    expect(w.emitted('moveHit')![1][1]).toBe(rows[0].hit.target_us - 100_000)
  })

  it('markers are a roving tab stop (one in the tab order); Up/Down move focus between markers; every marker has a 24 px hit box', async () => {
    const w = mountWith(VideoTimeline, props)
    const ms = w.findAll('[data-hit-marker]')
    expect(ms.filter((m) => m.attributes('tabindex') === '0').length).toBe(1)
    expect(ms.every((m) => /\bw-6\b/.test(m.classes().join(' ')) && /\bh-7\b/.test(m.classes().join(' ')))).toBe(true)
    ;(ms[0].element as HTMLElement).focus()
    await ms[0].trigger('keydown', { key: 'ArrowDown' })
    expect(document.activeElement).toBe(ms[1].element)
    await ms[1].trigger('keydown', { key: 'ArrowUp' })
    expect(document.activeElement).toBe(ms[0].element)
  })

  it('scene transition buttons seek, the add-hit control emits, and a failed video shows a message instead of fake footage', async () => {
    const w = mountWith(VideoTimeline, props)
    await w.find('button[title*="Scene 2 starts here"]').trigger('click')
    expect(w.emitted('time')!.at(-1)).toEqual([20e6])
    await w.findAll('button').find((b) => b.text() === 'Add hit at playhead')!.trigger('click')
    expect(w.emitted('addHit')).toBeTruthy()
    await w.find('video').trigger('error')
    expect(w.find('[role="alert"]').text()).toBe('The video preview could not be loaded.')
  })
})

describe('ArrangePanel: arrangement grid, per-cue tempo, repaint warning', () => {
  const arr = f60.arrangement
  const baseProps = (over: Record<string, unknown> = {}) => ({ projectId: 'p1', mode: 'precision', busy: false, planning: false, preflight: null, preflightCurrent: false, opts: { ...DEFAULT_ARRANGE_OPTS }, job: null, rec: arr, gate: null, gpu: arr.report.gpu ?? null, accent: 'synthetic', refused: null, available: 'ok', hitTimes: {}, ...over })

  it('shows the repaint warning with the opt-in switch in Precision and Scene Sync, not in Emotional', () => {
    const p = mountWith(ArrangePanel, baseProps())
    expect(p.find('[data-testid="repaint-warning"]').text()).toMatch(/slow and uses the GPU budget/)
    expect(p.find('[data-testid="repaint-warning"]').text()).not.toMatch(/B027/)
    const e = mountWith(ArrangePanel, baseProps({ mode: 'emotional' }))
    expect(e.find('[data-testid="repaint-warning"]').exists()).toBe(false)
    const cb = e.findAll('input[type="checkbox"]')
    expect(cb.every((c) => c.attributes('disabled') !== undefined)).toBe(true)
  })

  it('Arrange stays disabled until a current preflight exists; "Plan only" emits plan', async () => {
    const w = mountWith(ArrangePanel, baseProps())
    const run = w.findAll('button').find((b) => b.text() === 'Arrange')!
    expect(run.attributes('disabled')).toBeDefined()
    await w.findAll('button').find((b) => b.text() === 'Plan only (no GPU)')!.trigger('click')
    expect(w.emitted('plan')).toBeTruthy()
    const ok = mountWith(ArrangePanel, baseProps({ preflightCurrent: true, preflight: { data: { ok_for_gpu: true, conflicts: [], blocking_conflicts: [], cues: [] }, revisionId: 'r' } }))
    const run2 = ok.findAll('button').find((b) => b.text() === 'Arrange')!
    expect(run2.attributes('disabled')).toBeUndefined()
    await run2.trigger('click')
    expect(ok.emitted('arrange')![0][0]).toMatchObject({ generate: 'missing', repaint: false })
  })

  it('renders the arrangement grid with per-cue measured vs requested tempo, drift and the refusal reason in words', () => {
    const w = mountWith(ArrangementGrid, { cues: arr.report.cues })
    const items = w.findAll('li[data-cue]')
    expect(items.length).toBe(arr.report.cues.length)
    expect(w.text()).toMatch(/Measured tempo/)
    expect(w.text()).toMatch(/Requested tempo/)
    expect(w.text()).toMatch(/\d+\.\d bpm/)
    const refused = items.find((i) => i.text().includes('double or half'))
    expect(refused, 'TEMPO_AMBIGUOUS shown as a sentence').toBeTruthy()
    expect(textOutsideDetails(w.element)).not.toMatch(RAW_ID)
    expect(textOutsideDetails(w.element)).not.toMatch(/cue-00\d/) // internal cue ids only inside technical details
  })

  it('whole panel with the real 60 s arrangement and a gpu budget exceeded shows no raw identifier outside technical details (en and bn)', () => {
    for (const loc of ['en', 'bn'] as const) {
      const w = mountWith(ArrangePanel, baseProps(), loc)
      const txt = textOutsideDetails(w.element)
      expect(txt, loc).not.toMatch(RAW_ID)
      expect(txt, loc).not.toContain('scoreStudio.')
      if (loc === 'bn') expect(txt).toMatch(/[ঀ-৿]/)
    }
  })

  it('a running job shows a progressbar with a name and a stage label; an unknown stage is generic', () => {
    const w = mountWith(ArrangePanel, baseProps({ job: { jobId: 'abcdef123456', status: 'running', stage: 'warp_step_x', progress: 0.4, error: null, gpu: null } }))
    expect(w.find('[role="progressbar"]').attributes('aria-valuenow')).toBe('40')
    expect(w.find('[role="progressbar"]').attributes('aria-label')).toBe('Arrangement progress')
    expect(textOutsideDetails(w.element)).not.toContain('warp_step_x')
  })
})

describe('Scene Sync / Precision mode controls', () => {
  const props = { mode: 'scene_sync', settings: { tempo_bpm: null, climax_us: null, climax_scene_id: null, instruments: [], genre: '', mood: '', intensity: 0.5, opening: 'fade_in', development: 'steady', ending: 'fade', vocal: false, reference_traits: [], sync_strength: 0.5, ducking: { depth_db: 12, attack_ms: 50, release_ms: 300 } } as never, busy: false }
  it('is a radiogroup; arrow keys ask for confirmation before switching mode; confirming emits the mode', async () => {
    const w = mountWith(CreativeControls, props)
    const radios = w.findAll('[role="radio"]')
    expect(radios.map((r) => r.text())).toEqual(['Emotional', 'Scene Sync', 'Precision'])
    expect(radios.map((r) => r.attributes('aria-checked'))).toEqual(['false', 'true', 'false'])
    expect(radios.map((r) => r.attributes('tabindex'))).toEqual(['-1', '0', '-1'])
    await radios[1].trigger('keydown', { key: 'ArrowRight' })
    expect(w.emitted('mode')).toBeUndefined()
    expect(w.text()).toContain('drafts a new cue sheet')
    await w.findAll('button').find((b) => b.text() === 'Switch mode')!.trigger('click')
    expect(w.emitted('mode')![0]).toEqual(['precision'])
  })
  it('the Precision hint states the mandatory-hit guarantee in English and Bangla', () => {
    expect(mountWith(CreativeControls, { ...props, mode: 'precision' }).text()).toMatch(/never silently removed/)
    expect(mountWith(CreativeControls, { ...props, mode: 'precision' }, 'bn').text()).toContain('নীরবে বাদ যায় না')
  })
})

describe('Precision optional 8 % stretch', () => {
  const base = { mode: 'precision', settings: { tempo_bpm: null, climax_us: null, climax_scene_id: null, instruments: [], genre: '', mood: '', intensity: 0.5, opening: 'fade_in', development: 'steady', ending: 'fade', vocal: false, reference_traits: [], sync_strength: 0.5, ducking: { depth_db: 12, attack_ms: 50, release_ms: 300 } } as never, busy: false }
  it('is shown only in Precision, off by default, and emits the opt-in setting', async () => {
    const w = mountWith(CreativeControls, base)
    const box = w.find('#vs-c-ext')
    expect(box.exists()).toBe(true)
    expect((box.element as HTMLInputElement).checked).toBe(false)
    expect(w.text()).toContain('Allow up to 8 % stretch (optional, default 6 %)')
    await box.setValue(true)
    expect(w.emitted('settings')![0]).toEqual([{ precision_extended_stretch: true }])
    expect(mountWith(CreativeControls, { ...base, mode: 'scene_sync' }).find('#vs-c-ext').exists()).toBe(false)
    expect(mountWith(CreativeControls, base, 'bn').text()).toContain('৮ % পর্যন্ত')
  })
})

describe('Export gate and export panel', () => {
  const items = f60.export_gate.unresolved_mandatory as never
  const ids = (items as { hit_id: string }[]).map((i) => i.hit_id)
  const gateProps = { ids, named: true, times: {}, busy: false, items, arrangementId: f60.export_gate.arrangement_id }

  it('Export anyway needs the acknowledgement checkbox; accepting emits every unresolved id with the author', async () => {
    const w = mountWith(ExportGate, gateProps)
    const go = w.findAll('button').find((b) => b.text() === 'Export anyway')!
    expect(go.attributes('disabled')).toBeDefined()
    await w.find('#vs-gate-author').setValue('Reviewer')
    await w.find('input[type="checkbox"]').setValue(true)
    expect(go.attributes('disabled')).toBeUndefined()
    await go.trigger('click')
    expect(w.emitted('accept')![0]).toEqual([ids, 'Reviewer'])
    await w.findAll('button').find((b) => b.text() === 'Do not export')!.trigger('click')
    expect(w.emitted('cancel')).toBeTruthy()
  })
  it('lists the reasons as sentences, with no raw identifier outside technical details (en, bn)', () => {
    for (const loc of ['en', 'bn'] as const) {
      const w = mountWith(ExportGate, gateProps, loc)
      expect(w.findAll('li.rounded').length).toBe(ids.length)
      expect(textOutsideDetails(w.element), loc).not.toMatch(RAW_ID)
      expect(w.find('[role="alertdialog"]').exists()).toBe(true)
    }
  })
  it('the export panel shows the gate warning with the conflict and does not mark an unreported encoder as available', async () => {
    const w = mountWith(ExportPanel, { capabilities: { encoders: { wav: true, mp3: false } }, exportState: { jobId: null, status: 'idle', artifactIds: [], error: null }, busy: false, ready: true, hasTakes: true,
      conflict: { hitIds: ids, items, arrangementId: 'a', message: '', req: {} }, hitTimes: {}, gate: null })
    expect(w.text()).toContain('encoder not installed')
    expect(w.text()).toContain('availability not reported')
    expect(w.find('[role="alertdialog"]').exists()).toBe(true)
    const wav = w.findAll('input[type="checkbox"]')[0]
    expect(wav.attributes('disabled')).toBeUndefined()
  })
})

describe('Rights dialog keyboard behaviour', () => {
  it('moves focus in, keeps Tab inside, closes on Escape and returns focus to the opener', async () => {
    const opener = document.createElement('button'); document.body.appendChild(opener); opener.focus()
    const w = mountWith(AttestationDialog, { open: false, purpose: 'export' })
    await w.setProps({ open: true }); await nextTick(); await nextTick()
    const dlg = w.find('[role="dialog"]')
    expect(dlg.attributes('aria-modal')).toBe('true')
    expect(document.activeElement?.getAttribute('type')).toBe('checkbox')
    const confirm = w.findAll('button').find((b) => b.text() === 'Confirm and continue')!
    expect(confirm.attributes('disabled')).toBeDefined()
    await w.find('input[data-autofocus]').setValue(true)
    expect(confirm.attributes('disabled')).toBeUndefined()
    ;(confirm.element as HTMLElement).focus()
    await dlg.trigger('keydown', { key: 'Tab' })
    expect(dlg.element.contains(document.activeElement)).toBe(true)
    await dlg.trigger('keydown', { key: 'Escape' })
    expect(w.emitted('cancel')).toBeTruthy()
    w.unmount()
  })
})

describe('Status and summary components', () => {
  it('HitBadge writes the state in words for all six states (colour and glyph only reinforce)', () => {
    const want = { honoured: 'Honoured', placed: 'Placed, not confirmed in the mix', unresolved: 'Unresolved', excluded: 'Excluded by mode', accepted: 'Accepted unresolved', unmeasured: 'Not measured' }
    for (const [st, txt] of Object.entries(want)) expect(mountWith(HitBadge, { cls: 'mandatory', state: st }).text()).toContain(txt)
  })
  it('SyncSummary on the real 30 s report: eligible 7/10 (placed hits not counted), engineering-only label, policy hash only in details', () => {
    const rep = arrangementToSyncReport(f30.arrangement)!
    const rows = rowsOf(f30.arrangement)
    const summary = summarize(rows, rep)
    const w = mountWith(SyncSummary, { report: rep, summary, band, hasBaseline: false, busy: false, rule: f30.arrangement.report.aggregates?.honoured_rule, chance: chanceView(f30.arrangement.report.chance_level) })
    expect(w.text()).toContain('7/10')
    expect(w.text()).toContain('no listening approval')
    expect(w.find('[data-testid="placed-note"]').text()).toMatch(/3 hit\(s\) placed but not confirmed/)
    expect(textOutsideDetails(w.element)).not.toMatch(RAW_ID)
    expect(textOutsideDetails(w.element)).not.toMatch(/[0-9a-f]{12}/)
  })
  it('StatusBanner: backend unavailable, a translated error with technical details collapsed, and Retry/Dismiss emit', async () => {
    const w = mountWith(StatusBanner, { backend: 'unavailable', error: null, notice: '', capabilities: null })
    expect(w.text()).toContain('The Score Studio backend is not available')
    await w.findAll('button').find((b) => b.text() === 'Try again')!.trigger('click')
    expect(w.emitted('retry')).toBeTruthy()
    const e = mountWith(StatusBanner, { backend: 'ok', error: { code: 'WEIRD_CODE', key: 'generic', message: 'Traceback boom', hint: '' }, notice: '', capabilities: { ffmpeg: false } })
    expect(textOutsideDetails(e.element)).not.toContain('WEIRD_CODE')
    expect(textOutsideDetails(e.element)).not.toContain('Traceback boom')
    expect(e.text()).toContain('FFmpeg was not found')
    expect(e.find('[role="alert"]').exists()).toBe(true)
  })
  it('CodeText: known code translated (en/bn), unknown code generic with the code inside details', () => {
    expect(mountWith(CodeText, { family: 'hits.reason', code: 'BAR_EDIT_INFEASIBLE' }).text()).toMatch(/closer than one bar/)
    expect(mountWith(CodeText, { family: 'hits.reason', code: 'BAR_EDIT_INFEASIBLE' }, 'bn').text()).toMatch(/[ঀ-৿]/)
    const u = mountWith(CodeText, { family: 'hits.reason', code: 'GPU_BUDGET_EXHAUSTED_V2' })
    expect(textOutsideDetails(u.element)).not.toContain('GPU_BUDGET_EXHAUSTED_V2')
    expect(u.find('code').text()).toBe('GPU_BUDGET_EXHAUSTED_V2')
    const gate = parseGateBody({ unresolved_mandatory: [] })
    expect(gate).toBeTruthy()
  })
})
