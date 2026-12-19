// REM-008 (change the lyrics of one section) and REM-005 (continuation preview, adjustable boundary) in the remix panel:
// the real component is mounted, the backend calls are stubbed at fetch (this proves the wiring and wording, not the audio).
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { createI18n } from 'vue-i18n'
import en from '../../src/locales/en'
import remixEn from '../../src/locales/remix.en'
import RemixToolsPanel from '../../src/components/library/RemixToolsPanel.vue'
import { lyricSections } from '../../src/api/remix'

const LYR = '[verse]\nline one\nline two\n\n[chorus]\nhook a\nhook b'
const calls: { url: string; body: any }[] = []
const submit = vi.fn(async () => [{ id: 9 }])

vi.mock('../../src/stores/genQueue', () => ({ useGenQueueStore: () => ({ submit }) }))
vi.mock('../../src/api/tracks', () => ({ listTracks: async () => [{ id: 1, title: 'song', lyrics: LYR, duration_ms: 20000 }, { id: 2, title: 'other', lyrics: '', duration_ms: 20000 }] }))
vi.mock('../../src/composables/useSourceRights', () => ({ withTrackRights: async (_id: number, _u: string, _s: string, run: () => Promise<unknown>) => run() }))

function mountPanel() {
  const i18n = createI18n({ legacy: false, locale: 'en', fallbackLocale: 'en', messages: { en: { ...(en as object), ...(remixEn as object) } } as never })
  return mount(RemixToolsPanel, { props: { trackId: 1 }, global: { plugins: [i18n], stubs: { WaveformPlayer: true } } })
}

beforeEach(() => {
  setActivePinia(createPinia()); calls.length = 0; submit.mockClear()
  globalThis.fetch = vi.fn(async (url: any, init?: any) => {
    const u = String(url); const body = init?.body ? JSON.parse(init.body) : null; calls.push({ url: u, body })
    const json = (o: unknown) => new Response(JSON.stringify(o), { status: 200, headers: { 'Content-Type': 'application/json' } })
    if (u.endsWith('/lyric-repaint/plan')) return json({ track_id: 1, section: body.section, duration_s: 20, merged_lyrics: '[verse]\nline one\nline two\n\n[chorus]\n' + body.new_lyrics, sections: [], interval: { start_s: 10, end_s: 20, source: 'estimated_from_line_share' }, change: { old: ['hook a'], new: ['x'], changed_lines: 3, unchanged: false }, request: { prompt: 'p', model: 'm', task_type: 'repaint', repainting_start: 10, repainting_end: 20 }, note: '' })
    if (u.endsWith('/lyric-repaint/compare')) return json({ outside_bit_identical: true, outside_unchanged: true, outside_diff_db: -240, inside_diff_db: -0.8, inside_changed: true, interval_only_changed: true, inside_waveform_corr: 0.4, lyrics_diff: ['- hook a', '+ x'], interval_s: [10, 20], note: '' })
    if (u.endsWith('/continue/plan')) return json({ track_id: 1, duration_s: 20, requested_boundary_s: body.boundary_s ?? 20, boundary_s: body.snap ? 16.88 : (body.boundary_s ?? 20), snapped: !!body.snap, candidates: [{ time_s: 16.88, cut_energy_db: -43, on_beat: false, distance_from_requested_s: 0.88, risk: -40 }], request: { prompt: 'p', task_type: 'repaint' }, original_exact_until_s: 15.73, context_url: '/api/remix/continue/file/continue_0123456789abcdef.wav', preview_url: '/api/remix/continue/file/continue_preview_0123456789abcdef.wav', note: '' })
    if (u.endsWith('/seam')) return json({ available: true, click_ratio: 0.1, spectral_jump_ratio: 1.4, boundary_s: body.boundary_s })
    if (u.includes('/api/remix/continue/file/') || u.includes('/audio')) return new Response(new Blob(['RIFF']), { status: 200 })
    return json({})
  }) as never
})

describe('lyricSections', () => {
  it('splits like the backend: tags open sections, blanks are ignored, text before a tag is its own section', () => {
    expect(lyricSections(LYR).map((s) => [s.tag, s.lines.length])).toEqual([['[verse]', 2], ['[chorus]', 2]])
    expect(lyricSections('plain\n[a]\nx')[0]).toEqual({ index: 0, tag: '', lines: ['plain'] })
    expect(lyricSections('')).toEqual([])
  })
})

describe('remix panel: change lyrics in a section', () => {
  it('plans the repaint, flags an estimated interval, submits the job with the new words and measures the result', async () => {
    const w = mountPanel(); await flushPromises()
    await w.find('button[aria-expanded]').trigger('click')
    await w.find('[data-testid="lyric-section"]').setValue(1)
    expect((w.find('[data-testid="lyric-text"]').element as HTMLTextAreaElement).value).toBe('hook a\nhook b')
    await w.find('[data-testid="lyric-text"]').setValue('brand new hook')
    await w.find('[data-testid="lyric-plan"]').trigger('click'); await flushPromises()
    expect(calls.find((c) => c.url.endsWith('/lyric-repaint/plan'))?.body).toMatchObject({ track_id: 1, section: 1, new_lyrics: 'brand new hook' })
    expect(w.find('[data-testid="lyric-estimated"]').exists()).toBe(true)
    await w.find('[data-testid="lyric-run"]').trigger('click'); await flushPromises()
    expect(submit).toHaveBeenCalledTimes(1)
    const [engine, batch, , name] = submit.mock.calls[0] as unknown as [string, any[], Blob, string]
    expect(engine).toBe('ace_step'); expect(name).toBe('track_1.wav')
    expect(batch[0].request).toMatchObject({ task_type: 'repaint', repainting_start: 10, repainting_end: 20 })
    expect(batch[0].save.lyrics).toContain('brand new hook'); expect(batch[0].save.params.ref_track_id).toBe(1)
    expect(w.find('[data-testid="lyric-queued"]').text()).toContain('9')
    await w.find('[data-testid="lyric-out"]').setValue(2); await w.find('[data-testid="lyric-compare"]').trigger('click'); await flushPromises()
    expect(w.find('[data-testid="lyric-compare-result"]').text()).toContain('Only the interval changed')
    expect(w.find('[data-testid="lyric-compare-result"]').text()).toContain('+ x')
  })

  it('says so when the track has no lyrics', async () => {
    const i18n = createI18n({ legacy: false, locale: 'en', fallbackLocale: 'en', messages: { en: { ...(en as object), ...(remixEn as object) } } as never })
    const w = mount(RemixToolsPanel, { props: { trackId: 2 }, global: { plugins: [i18n], stubs: { WaveformPlayer: true } } }); await flushPromises()
    await w.find('button[aria-expanded]').trigger('click')
    expect(w.find('[data-testid="lyric-none"]').exists()).toBe(true); expect(w.find('[data-testid="lyric-plan"]').exists()).toBe(false)
  })
})

describe('remix panel: continue a song', () => {
  it('previews the kept audio, offers cut points, moves the boundary to one, and submits the context as the source', async () => {
    const w = mountPanel(); await flushPromises()
    await w.find('button[aria-expanded]').trigger('click')
    await w.find('[data-testid="cont-boundary"]').setValue(16)
    await w.find('[data-testid="cont-plan"]').trigger('click'); await flushPromises()
    expect(calls.find((c) => c.url.endsWith('/continue/plan'))?.body).toMatchObject({ track_id: 1, boundary_s: 16, extra_s: 10, snap: false })
    expect(w.find('[data-testid="cont-plan-result"]').text()).toContain('16 s')
    await w.find('[data-testid="cont-candidate"]').trigger('click'); await flushPromises()
    const last = calls.filter((c) => c.url.endsWith('/continue/plan')).pop()!
    expect(last.body.boundary_s).toBe(16.88)
    expect((w.find('[data-testid="cont-boundary"]').element as HTMLInputElement).value).toBe('16.88')
    await w.find('[data-testid="cont-run"]').trigger('click'); await flushPromises()
    expect(submit).toHaveBeenCalledTimes(1)
    expect((submit.mock.calls[0] as any)[3]).toBe('continue_1.wav')
    expect(w.find('[data-testid="cont-queued"]').exists()).toBe(true)
    await w.find('[data-testid="cont-out"]').setValue(2); await w.find('[data-testid="cont-seam"]').trigger('click'); await flushPromises()
    expect(w.find('[data-testid="cont-seam-result"]').text()).toContain('click ratio 0.1')
  })

  it('the snap box asks the backend for the best nearby point', async () => {
    const w = mountPanel(); await flushPromises()
    await w.find('button[aria-expanded]').trigger('click')
    await w.find('[data-testid="cont-snap"]').setValue(true)
    await w.find('[data-testid="cont-plan"]').trigger('click'); await flushPromises()
    expect(calls.find((c) => c.url.endsWith('/continue/plan'))?.body.snap).toBe(true)
    expect((w.find('[data-testid="cont-boundary"]').element as HTMLInputElement).value).toBe('16.88')
  })
})
