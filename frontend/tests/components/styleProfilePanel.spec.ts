// StyleProfilePanel: mounted in jsdom with a stubbed fetch that mimics /api/style. Checks the rights gate in the form,
// the multipart request (attestation included), weight percentages and the conditioning request.
import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'
import StyleProfilePanel from '../../src/components/style/StyleProfilePanel.vue'

const row = (id: string, name: string, bpm: number) => ({ id, name, kind: 'reference', revision: 1, reference_audio_allowed: true, traits: { bpm, key: 'C major', descriptors: [], density: null, brightness: null, structure: null } })
const calls: { url: string; init?: RequestInit }[] = []
function stub(items = [row('a'.repeat(32), 'one', 120), row('b'.repeat(32), 'two', 90)]) {
  calls.length = 0
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init })
    if (url === '/api/l23/ui-session') return new Response(JSON.stringify({ header: 'X-L23-UI-Session', secret: 's3cret' }), { status: 200 })
    const body = url.endsWith('/conditioning') ? { conditioning: { caption: 'warm pads', bpm: 105, keyscale: 'C Major', frozen_profiles: [], warnings: [], reference_audio: { allowed: false, source_sha256: null } } } : { items }
    return new Response(JSON.stringify(body), { status: 200 })
  }))
}
afterEach(() => vi.unstubAllGlobals())

describe('StyleProfilePanel', () => {
  it('lists profiles and shows normalized weights', async () => {
    stub()
    const w = mount(StyleProfilePanel, { attachTo: document.body })
    await flushPromises()
    expect(w.text()).toContain('one')
    const boxes = w.findAll('input[type=checkbox]')
    await boxes[0].setValue(true); await boxes[1].setValue(true)
    const nums = w.findAll('input[type=number]')
    await nums[0].setValue(3)
    expect(w.text()).toContain('75%'); expect(w.text()).toContain('25%')
  })

  it('refuses to create without rights confirmation and sends the attestation when given', async () => {
    stub()
    const w = mount(StyleProfilePanel, { attachTo: document.body })
    await flushPromises()
    const btn = w.findAll('button').find((b) => b.text().startsWith('Analyse'))!
    expect(btn.attributes('disabled')).toBeDefined()
    const file = new File([new Uint8Array(10)], 'r.wav', { type: 'audio/wav' })
    const input = w.find('input[type=file]')
    Object.defineProperty(input.element, 'files', { value: [file], configurable: true })
    await input.trigger('change')
    const texts = w.findAll('input[type=text]')
    await texts[1].setValue('profile 1'); await texts[2].setValue('Me')
    expect(btn.attributes('disabled')).toBeDefined()  // still not confirmed
    await w.findAll('input[type=checkbox]').at(-1)!.setValue(true)
    expect(btn.attributes('disabled')).toBeUndefined()
    await btn.trigger('click'); await flushPromises()
    const post = calls.find((c) => c.url === '/api/style/profiles/from-reference')!
    const fd = post.init!.body as FormData
    expect(JSON.parse(fd.get('attestation') as string)).toMatchObject({ rights_holder: 'Me', basis: 'own_recording', confirmed: true })
    expect(fd.get('name')).toBe('profile 1')
    expect((post.init!.headers as Record<string, string>)['X-L23-UI-Session']).toBe('s3cret') // the attestation is made by the trusted UI session (WP09)
  })

  it('applies chosen profiles to the prompt', async () => {
    stub()
    const w = mount(StyleProfilePanel, { attachTo: document.body })
    await flushPromises()
    await w.findAll('input[type=checkbox]')[0].setValue(true)
    await w.findAll('button').find((b) => b.text() === 'Apply to prompt')!.trigger('click'); await flushPromises()
    const post = calls.find((c) => c.url === '/api/style/conditioning')!
    expect(JSON.parse(post.init!.body as string).profiles).toEqual([{ id: 'a'.repeat(32), weight: 1 }])
    expect(w.emitted('apply')![0][0]).toMatchObject({ bpm: 105, keyscale: 'C Major' })
    expect(w.text()).toContain('warm pads')
  })
})
