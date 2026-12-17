import { describe, expect, it } from 'vitest'
import HitPanel from '../../src/components/score/studio/HitPanel.vue'
import en from '../../src/locales/en'
import { band, loadFx, mountWith, rowsOf, textOutsideDetails, RAW_ID } from './helpers'

const f30 = loadFx('030s'), f60 = loadFx('060s')
const base = (rows: ReturnType<typeof rowsOf>, selectedId: string | null = null, extra: Record<string, unknown> = {}) =>
  ({ rows, band, selectedId, busy: false, correction: null, arrangement: 'ok', mode: 'precision', ...extra })

describe('HitPanel (real live reports)', () => {
  it('renders every hit with its written state, and the placed hits are not shown as honoured', () => {
    const rows = rowsOf(f30.arrangement)
    const w = mountWith(HitPanel, base(rows))
    const trs = w.findAll('tbody tr')
    expect(trs.length).toBe(rows.length)
    const placed = trs.filter((tr) => tr.text().includes('Placed, not confirmed in the mix'))
    expect(placed.length).toBe(3)
    for (const tr of placed) expect(tr.text()).not.toMatch(/Honoured/)
    expect(w.text()).toContain('Honoured')
  })

  it('selecting an unresolved hit shows the translated reason and enables Request correction; clicking emits the strategy', async () => {
    const rows = rowsOf(f60.arrangement)
    const bad = rows.find((r) => r.state === 'unresolved' && r.cls === 'mandatory')!
    const w = mountWith(HitPanel, base(rows))
    const rowBtn = w.findAll('tbody tr')[rows.indexOf(bad)].find('button')
    await rowBtn.trigger('click')
    expect(w.emitted('select')![0]).toEqual([bad.hit.id])
    await w.setProps({ selectedId: bad.hit.id })
    const txt = textOutsideDetails(w.element)
    expect(txt).not.toMatch(RAW_ID)
    const run = w.findAll('button').find((b) => b.text() === 'Request correction')!
    expect(run.attributes('disabled')).toBeUndefined()
    await w.find('#vs-corr-s').setValue('warp')
    await run.trigger('click')
    expect(w.emitted('correct')![0]).toEqual([bad.hit.id, 'warp'])
  })

  it('Emotional mode offers only auto and warp', async () => {
    const rows = rowsOf(f60.arrangement)
    const bad = rows.find((r) => r.state === 'unresolved')!
    const w = mountWith(HitPanel, base(rows, bad.hit.id, { mode: 'emotional' }))
    expect(w.findAll('#vs-corr-s option').map((o) => o.attributes('value'))).toEqual(['auto', 'warp'])
  })

  it('the correction control is disabled while a request is running, and a result is never claimed from the job', async () => {
    const rows = rowsOf(f60.arrangement)
    const bad = rows.find((r) => r.state === 'unresolved')!
    const w = mountWith(HitPanel, base(rows, bad.hit.id, { correction: { hitId: bad.hit.id, status: 'running', jobId: 'job-12345678', error: null } }))
    expect(w.findAll('button').find((b) => b.text() === 'Request correction')!.attributes('disabled')).toBeDefined()
    expect(w.text()).toContain('only known from the next measured report')
    const done = mountWith(HitPanel, base(rows, bad.hit.id, { correction: { hitId: bad.hit.id, status: 'done', jobId: 'j', error: null } }))
    expect(done.text()).toContain('Whether it worked is decided by the new measurement')
  })

  it('an unknown reason code renders a generic translated sentence and the code only inside technical details', () => {
    const rows = rowsOf(f60.arrangement)
    const bad = rows.find((r) => r.state === 'unresolved')!
    bad.reason = 'TOTALLY_NEW_REASON_CODE'
    const w = mountWith(HitPanel, base(rows, bad.hit.id))
    expect(textOutsideDetails(w.element)).not.toContain('TOTALLY_NEW_REASON_CODE')
    expect(textOutsideDetails(w.element)).toContain('An unrecognised value was reported by the backend.')
    expect(w.findAll('details code').map((c) => c.text())).toContain('TOTALLY_NEW_REASON_CODE')
  })

  it('every known reason code translates in English and Bangla with no raw identifier outside technical details', () => {
    const rows = rowsOf(f60.arrangement)
    const bad = rows.find((r) => r.state === 'unresolved')!
    const codes = [...JSON.stringify(en.scoreStudio.hits.reason).matchAll(/"([A-Z_]+)":/g)].map((m) => m[1])
    for (const loc of ['en', 'bn'] as const) for (const code of codes) {
      bad.reason = code
      const w = mountWith(HitPanel, base(rows, bad.hit.id), loc)
      const t = textOutsideDetails(w.element)
      expect(t, `${loc} ${code}`).not.toMatch(RAW_ID)
      expect(t, `${loc} ${code}`).not.toContain('scoreStudio.')
      w.unmount()
    }
  })

  it('the class select asks before lowering a mandatory hit', async () => {
    const rows = rowsOf(f60.arrangement)
    const m = rows.find((r) => r.cls === 'mandatory')!
    const w = mountWith(HitPanel, base(rows, m.hit.id))
    await w.find(`#h-c-${m.hit.id}`).setValue('optional')
    expect(w.emitted('classify')).toBeUndefined()
    expect(w.text()).toContain('Keep mandatory')
  })
})
