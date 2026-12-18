// ReferenceStudioPanel: analysis display, artist-name rewrite + approval, originality verdict + decision. fetch is stubbed.
import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'
import ReferenceStudioPanel from '../../src/components/style/ReferenceStudioPanel.vue'

const calls: { url: string; init?: RequestInit }[] = []
const review = (flagged: boolean) => ({ review: { id: 'r1', candidate_track_id: 2, threshold: 0.6, top_score: flagged ? 0.8 : 0.2, flagged, decision: 'pending', decision_note: '', skipped: [],
  results: [{ track_id: 1, title: 'A', score: flagged ? 0.8 : 0.2, chroma: 0.7, rhythm: 0.9, transpose_semitones: 0, offset_sec: 1.5, overlap_sec: 20, flagged }] } })
function stub(flagged = true) {
  calls.length = 0
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init })
    let body: unknown = {}
    if (url === '/api/tracks') body = { data: [{ id: 1, title: 'A' }, { id: 2, title: 'B' }] }
    else if (url === '/api/style/profiles') body = { items: [] }
    else if (url === '/api/style/originality/config') body = { threshold: 0.6 }
    else if (url.endsWith('/analysis')) body = { analysis: { duration_sec: 30, tempo: { bpm: 100, confidence: 0.73 }, key: { tonic: 'C', mode: 'major', confidence: 1 } }, traits: {}, tags: { instruments: ['drums'], mood: ['bright'], note: 'Estimated' } }
    else if (url === '/api/style/artist-descriptor') body = { cleaned_text: 'a song', message: 'rewrite', voice_clone_request: true, proposals: [{ name_removed: 'x', known: true, traits: { descriptors: ['four-on-the-floor kick'], bpm: 122, density: 'moderate' }, note: '' }] }
    else if (url === '/api/style/artist-descriptor/approve') body = { profile: { id: 'p' } }
    else if (url === '/api/style/originality/check') body = review(flagged)
    else if (url.endsWith('/decision')) body = { review: { ...review(flagged).review, decision: 'regenerate' } }
    return new Response(JSON.stringify(body), { status: 200 })
  }))
}
afterEach(() => vi.unstubAllGlobals())
const btn = (w: ReturnType<typeof mount>, t: string) => w.findAll('button').find((b) => b.text() === t)!

describe('ReferenceStudioPanel', () => {
  it('shows tempo and key with confidence and estimated tags', async () => {
    stub(); const w = mount(ReferenceStudioPanel); await flushPromises()
    await w.find('#rs-an-track').setValue(1); await btn(w, 'Analyse').trigger('click'); await flushPromises()
    const t = w.find('[data-testid=rs-analysis-result]').text()
    expect(t).toContain('100 BPM, confidence 73%'); expect(t).toContain('C major, confidence 100%'); expect(t).toContain('Instruments (estimated)')
  })

  it('artist rewrite needs a profile name before approving and sends approved=true', async () => {
    stub(); const w = mount(ReferenceStudioPanel); await flushPromises()
    await w.find('[data-testid=rs-artist] input[type=text]').setValue('in the style of Someone')
    await btn(w, 'Show trait rewrite').trigger('click'); await flushPromises()
    expect(w.text()).toContain('Copying a person')
    const approve = btn(w, 'Approve these traits'); expect(approve.attributes('disabled')).toBeDefined()
    const name = w.find('[data-testid=rs-artist-proposal]').findAll('input[type=text]').at(-1)!
    await name.setValue('house groove'); expect(approve.attributes('disabled')).toBeUndefined()
    await approve.trigger('click'); await flushPromises()
    const post = calls.find((c) => c.url.endsWith('/approve'))!
    expect(JSON.parse(post.init!.body as string)).toMatchObject({ name: 'house groove', approved: true })
  })

  it('flags a close take and persists the regenerate decision', async () => {
    stub(true); const w = mount(ReferenceStudioPanel); await flushPromises()
    const og = w.find('[data-testid=rs-originality]')
    await og.find('select').setValue(2)
    await og.findAll('input[type=checkbox]')[0].setValue(true)
    await btn(w, 'Check similarity').trigger('click'); await flushPromises()
    expect(w.find('[data-testid=rs-review-verdict]').text()).toContain('Too close')
    await btn(w, 'Regenerate instead').trigger('click'); await flushPromises()
    expect(JSON.parse(calls.find((c) => c.url.endsWith('/decision'))!.init!.body as string).decision).toBe('regenerate')
    expect(w.find('[data-testid=rs-decision]').text()).toContain('regenerate')
  })

  it('says a different take looks original', async () => {
    stub(false); const w = mount(ReferenceStudioPanel); await flushPromises()
    const og = w.find('[data-testid=rs-originality]')
    await og.find('select').setValue(2); await og.findAll('input[type=checkbox]')[0].setValue(true)
    await btn(w, 'Check similarity').trigger('click'); await flushPromises()
    expect(w.find('[data-testid=rs-review-verdict]').text()).toContain('Looks original')
  })
})
