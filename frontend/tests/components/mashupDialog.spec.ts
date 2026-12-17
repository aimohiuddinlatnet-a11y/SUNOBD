// Mashup dialog + api: the request is sent as chosen, and a RIGHTS_REQUIRED refusal naming a track opens the shared rights
// dialog, records the attestation for that track and repeats the call (fetch stub with the backend's wire shapes).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import MashupDialog from '../../src/components/library/MashupDialog.vue'
import { createMashup, refusedTrackId } from '../../src/api/mashup'
import { confirmRights, rightsDialog } from '../../src/composables/useSourceRights'
import { resetTrust } from '../../src/api/l23Trust'
import { mountWith } from './helpers'

interface Call { url: string; method: string; body?: string }
let calls: Call[] = []
let mashupAnswers: Response[] = []
const json = (b: unknown, s = 200) => new Response(JSON.stringify(b), { status: s, headers: { 'Content-Type': 'application/json' } })
const refuse = (id: number) => json({ schema_version: 1, error: { code: 'RIGHTS_REQUIRED', message: `track ${id} is an uploaded file with no source-rights attestation; mashup is blocked`, hint: 'x' } }, 403)
const ok = () => json({ id: 9, title: 'Mashup 1 x 2', audio_url: '/api/tracks/9/audio', provenance: { sources: [], plan: {}, method: 'dsp', ai_generated: false } })

beforeEach(() => {
  calls = []; resetTrust()
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, method: init?.method ?? 'GET', body: typeof init?.body === 'string' ? init.body : undefined })
    if (url === '/api/mashup') return mashupAnswers.shift() ?? ok()
    if (url.startsWith('/api/tracks')) return json({ data: [{ id: 1, title: 'One', model: 'ace_step' }, { id: 2, title: 'Two', model: 'upload' }] })
    if (url.includes('ui-session')) return json({ header: 'X-L23-UI-Session', secret: 's' })
    return json({})
  }))
})
afterEach(() => { vi.unstubAllGlobals(); rightsDialog.open = false })

describe('mashup', () => {
  it('parses the refused track id only when it is one of the two sources', () => {
    expect(refusedTrackId('track 2 is an uploaded file', [1, 2])).toBe(2)
    expect(refusedTrackId('track 7 is an uploaded file', [1, 2])).toBeNull()
  })
  it('asks for the rights of the refused track, records the attestation and repeats', async () => {
    mashupAnswers = [refuse(2)]
    const p = createMashup({ a: { track_id: 1 }, b: { track_id: 2 }, mode: 'layer', reference: 'a', crossfade_s: 4, match_tempo: true, match_key: true })
    await vi.waitFor(() => expect(rightsDialog.open).toBe(true))
    expect(rightsDialog.ask?.trackId).toBe(2)
    confirmRights('Fake Holder', 'own_recording')
    const r = await p
    expect(r.id).toBe(9)
    expect(calls.filter((c) => c.url === '/api/mashup').length).toBe(2)
    expect(calls.some((c) => c.url === '/api/l23/source-rights' && c.method === 'POST')).toBe(true)
  })
  it('the dialog sends the chosen options and reports the saved track', async () => {
    const w = mountWith(MashupDialog, { trackId: 1, trackTitle: 'One' })
    await flushPromises()
    const q = <T extends Element>(id: string) => document.body.querySelector<T>(`[data-testid=${id}]`)!
    q<HTMLButtonElement>('mashup-run').click(); await flushPromises()
    expect(q('mashup-message').textContent).toContain('Choose a second track')
    const other = q<HTMLSelectElement>('mashup-other'); other.value = '2'; other.dispatchEvent(new Event('change'))
    const mode = q<HTMLSelectElement>('mashup-mode'); mode.value = 'crossfade'; mode.dispatchEvent(new Event('change'))
    await flushPromises()
    q<HTMLButtonElement>('mashup-run').click()
    await flushPromises()
    const sent = JSON.parse(calls.find((c) => c.url === '/api/mashup')!.body!)
    expect(sent).toMatchObject({ a: { track_id: 1 }, b: { track_id: 2 }, mode: 'crossfade', match_tempo: true })
    expect(q('mashup-message').textContent).toContain('Saved to the library')
    w.unmount()
  })
})
