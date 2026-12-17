// WP-03 frontend: audio uploads that the backend gates (Stable Audio context, ACE reference, YuE2 upload, ACE Music
// transcribe, LoRA dataset / training) carry the declaration + trusted header; expiry, revocation and plain-language
// refusals; the library panel (state + revoke). The backend is a fetch stub; the live check is qa/evidence/.../wp03_frontend.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import SourceRightsDialog from '../../src/components/shared/SourceRightsDialog.vue'
import TrackRightsPanel from '../../src/components/shared/TrackRightsPanel.vue'
import { cancelRights, rightsDialog, withAudioRights } from '../../src/composables/useSourceRights'
import { expiryFromDate } from '../../src/api/sourceRights'
import { submitJob } from '../../src/api/stableAudio'
import { transcribeSong } from '../../src/api/aceMusic'
import { startLoraTraining } from '../../src/api/aceStepTraining'
import { resetTrust } from '../../src/api/l23Trust'
import { ApiError } from '../../src/api/http'
import { mountWith } from './helpers'

interface Call { url: string; method: string; headers: Record<string, string>; body?: unknown }
let calls: Call[] = []
let handler: (c: Call) => Response | undefined = () => undefined
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
const err = (code: string, message = 'x') => json({ schema_version: 1, error: { code, message, hint: '' } }, 403)

beforeEach(() => {
  calls = []; handler = () => undefined; resetTrust()
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const c: Call = { url, method: init?.method ?? 'GET', headers: { ...((init?.headers ?? {}) as Record<string, string>) }, body: init?.body }
    calls.push(c)
    if (url === '/api/l23/ui-session') return json({ header: 'X-L23-UI-Session', secret: 'sek' })
    return handler(c) ?? json({ job_id: 'j1', queue_position: 0, status: 'queued' })
  }))
})
afterEach(() => { cancelRights(); vi.unstubAllGlobals() })

async function attest(holder = 'Asha', day = '') {
  await vi.waitFor(() => expect(rightsDialog.open).toBe(true))
  await flushPromises()
  const h = document.body.querySelector<HTMLInputElement>('input[type=text]')!
  h.value = holder; h.dispatchEvent(new Event('input'))
  if (day) { const d = document.body.querySelector<HTMLInputElement>('[data-testid=rights-expiry]')!; d.value = day; d.dispatchEvent(new Event('input')) }
  const box = document.body.querySelector<HTMLInputElement>('input[type=checkbox]')!
  box.checked = true; box.dispatchEvent(new Event('change'))
  await flushPromises()
  document.body.querySelector<HTMLButtonElement>('button[type=submit]')!.click()
}
let n = 0
const audio = () => new File([new Uint8Array([1, 2, 3, ++n])], 'ctx.wav', { type: 'audio/wav' }) // distinct bytes: the session remembers an attested file by hash
const decl = (c: Call) => JSON.parse(c.headers['X-L23-Source-Rights'])

describe('expiry', () => {
  it('expiryFromDate gives the end of the picked day, nothing for an empty or bad value', () => {
    expect(expiryFromDate('')).toBeUndefined()
    expect(expiryFromDate('nope')).toBeUndefined()
    const iso = expiryFromDate('2099-03-04')!
    expect(new Date(iso).getFullYear()).toBe(2099)
  })
  it('the dialog sends expires_at when a day is picked and refuses a past day', async () => {
    const w = mountWith(SourceRightsDialog)
    const p = submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, audio())
    await flushPromises()
    await attest('Asha', '2099-03-04')
    await p
    const post = calls.find((c) => c.url === '/api/sa3/v1/jobs')!
    expect(decl(post)).toMatchObject({ basis: 'attested', attested: true, holder: 'Asha [own_recording]' })
    expect(decl(post).expires_at).toMatch(/^2099-03-0[45]T/)
    expect(post.headers['X-L23-UI-Session']).toBe('sek')
    w.unmount()
  })
  it('a day in the past cannot be confirmed', async () => {
    const w = mountWith(SourceRightsDialog)
    withAudioRights({ key: 'k1', subject: 's', use: 'context' }, async () => 1).catch(() => undefined)
    await flushPromises()
    await attest('Asha', '2001-01-01')
    await flushPromises()
    expect(document.body.querySelector('[data-testid=source-rights-dialog]')).not.toBeNull()
    expect(document.body.textContent).toContain('future')
    w.unmount()
  })
})

describe('gated uploads', () => {
  it('Stable Audio context audio: asks once, sends declaration + session header, then reuses it for the same file', async () => {
    const w = mountWith(SourceRightsDialog)
    const f = audio()
    const p = submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, f)
    await flushPromises()
    await attest()
    await p
    const again = submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, f)
    await again // no dialog: remembered by sha256
    expect(calls.filter((c) => c.url === '/api/sa3/v1/jobs')).toHaveLength(2)
    expect(calls.every((c) => c.url !== '/api/sa3/v1/jobs' || !!c.headers['X-L23-Source-Rights'])).toBe(true)
    w.unmount()
  })
  it('a text job sends no rights header', async () => {
    await submitJob({ task: 'text', model: 'medium', prompt: 'x' })
    expect(calls.find((c) => c.url === '/api/sa3/v1/jobs')!.headers['X-L23-Source-Rights']).toBeUndefined()
  })
  it('an own track is declared own_generated without the trusted header or a question', async () => {
    await submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, audio(), '/api/sa3', { trackId: 7 })
    const post = calls.find((c) => c.url === '/api/sa3/v1/jobs')!
    expect(decl(post)).toEqual({ basis: 'own_generated', track_id: 7 })
    expect(post.headers['X-L23-UI-Session']).toBeUndefined()
  })
  it('transcribe sends the declaration', async () => {
    const w = mountWith(SourceRightsDialog)
    handler = (c) => (c.url.endsWith('/transcribe') ? json({ abc: 'X:1', seconds: 1 }) : undefined)
    const p = transcribeSong(audio())
    await flushPromises()
    await attest()
    expect((await p).abc).toBe('X:1')
    expect(calls.find((c) => c.url.endsWith('/transcribe'))!.headers['X-L23-Source-Rights']).toContain('attested')
    w.unmount()
  })
  it('LoRA training sends an attestation to the gated route', async () => {
    const w = mountWith(SourceRightsDialog)
    handler = (c) => (c.url.endsWith('/training/start') ? json({ data: { message: 'ok' } }) : undefined)
    const p = startLoraTraining({ tensor_dir: 'x' })
    await flushPromises()
    await attest()
    await p
    const post = calls.find((c) => c.url.endsWith('/training/start'))!
    expect(post.headers['X-L23-UI-Session']).toBe('sek')
    expect(decl(post).basis).toBe('attested')
    w.unmount()
  })
  it('declined dialog sends nothing', async () => {
    const w = mountWith(SourceRightsDialog)
    const p = submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, audio())
    p.catch(() => undefined)
    await vi.waitFor(() => expect(rightsDialog.open).toBe(true))
    cancelRights()
    await expect(p).rejects.toThrow()
    expect(calls.some((c) => c.url === '/api/sa3/v1/jobs')).toBe(false)
    w.unmount()
  })
})

describe('refusals are plain language', () => {
  it('RIGHTS_REQUIRED and CONSENT_REVOKED never show the raw code', async () => {
    handler = () => err('RIGHTS_REQUIRED', 'RIGHTS_REQUIRED: stable_audio_editor missing')
    await expect(submitJob({ task: 'text', model: 'medium', prompt: 'x' })).rejects.toSatisfy((e: ApiError) => !/RIGHTS_REQUIRED/.test(e.message) && /rights confirmation/.test(e.message))
    handler = () => err('CONSENT_REVOKED', 'the rights attestation has expired')
    await expect(submitJob({ task: 'text', model: 'medium', prompt: 'x' })).rejects.toSatisfy((e: ApiError) => /expired or was withdrawn/.test(e.message) && !/CONSENT_REVOKED/.test(e.message))
  })
  it('an expired attestation is forgotten and asked again', async () => {
    const w = mountWith(SourceRightsDialog)
    const f = audio()
    const p1 = submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, f)
    await flushPromises(); await attest(); await p1
    handler = () => err('CONSENT_REVOKED', 'expired')
    await expect(submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, f)).rejects.toThrow(/expired or was withdrawn/)
    handler = () => undefined
    const p3 = submitJob({ task: 'a2a', model: 'medium', prompt: 'x' }, f)
    await vi.waitFor(() => expect(document.body.querySelector('[data-testid=source-rights-dialog]')).not.toBeNull())
    await attest(); await p3
    w.unmount()
  })
})

describe('TrackRightsPanel', () => {
  it('shows the state and revoke posts to the backend after a warning', async () => {
    let state = 'valid'
    handler = (c) => {
      if (c.url === '/api/l23/source-rights/9') return json({ schema_version: 1, track_id: 9, state, holder: 'Asha [licensed]', expires_at: null })
      if (c.url === '/api/l23/source-rights/revoke') { state = 'revoked'; return json({ schema_version: 1, revoked: true, jobs_cancelled: 1 }) }
      if (c.url === '/api/jobs') return json({ jobs: [] })
      return undefined
    }
    const w = mountWith(TrackRightsPanel, { trackId: 9, title: 'Up' })
    await flushPromises()
    expect(w.get('[data-testid=track-rights-state]').attributes('data-state')).toBe('valid')
    expect(w.text()).toContain('Asha')
    await w.get('[data-testid=track-rights-revoke]').trigger('click')
    expect(w.get('[data-testid=track-rights-revoke-confirm]').text()).toContain('cancelled')
    await w.get('[data-testid=track-rights-revoke-do]').trigger('click')
    await flushPromises()
    const post = calls.find((c) => c.url === '/api/l23/source-rights/revoke')!
    expect(JSON.parse(post.body as string)).toEqual({ track_id: 9 })
    expect(w.get('[data-testid=track-rights-state]').attributes('data-state')).toBe('revoked')
    expect(w.get('[data-testid=track-rights-note]').exists()).toBe(true)
    w.unmount()
  })
})
