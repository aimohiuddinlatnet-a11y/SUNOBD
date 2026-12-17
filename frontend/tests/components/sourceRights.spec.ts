// Source-rights attestation UI (B043): the dialog, the job queue's use of it (genQueue.submit), stems / download
// retries, style conditioning in a job, the library search call and the REF-002 recorder. The backend is replaced by
// a fetch stub that answers with the backend's wire shapes; the live check is the Playwright run in qa/evidence.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import SourceRightsDialog from '../../src/components/shared/SourceRightsDialog.vue'
import StyleProfilePanel from '../../src/components/style/StyleProfilePanel.vue'
import { askSourceRights, cancelRights, RightsDeclinedError, rightsDialog, withTrackRights } from '../../src/composables/useSourceRights'
import { attestation, isRightsRequired, needsSourceRights, sourceTrackId } from '../../src/api/sourceRights'
import { ApiError } from '../../src/api/http'
import { resetTrust } from '../../src/api/l23Trust'
import { searchLibraryIds } from '../../src/api/library'
import { useGenQueueStore } from '../../src/stores/genQueue'
import { useStyleConditioningStore } from '../../src/stores/styleConditioning'
import { applyStyleConditioning } from '../../src/utils/styleConditioning'
import type { JobBatchEntry } from '../../src/api/jobs'
import { mountWith } from './helpers'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'

interface Call { url: string; method: string; headers: Record<string, string>; body?: unknown }
let calls: Call[] = []
type Handler = (c: Call) => Response | undefined
let handler: Handler = () => undefined
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
const rightsError = (message = 'this job uses source audio: a source-rights declaration is required') => json({ schema_version: 1, error: { code: 'RIGHTS_REQUIRED', message, hint: 'x' } }, 403)
const job = (id = 1) => ({ id, engine: 'ace_step', status: 'queued', batch_id: 'b', batch_index: 0, takes: 1, title: 't', stage: null, progress: null, error: null, created_at: '', started_at: null, finished_at: null, request: {}, save: { title: 't', lyrics: '', style: '', params: {} }, tracks: [] })

beforeEach(() => {
  calls = []
  handler = () => undefined
  resetTrust()
  setActivePinia(createPinia())
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const headers = Object.fromEntries(Object.entries((init?.headers ?? {}) as Record<string, string>))
    const c: Call = { url, method: init?.method ?? 'GET', headers, body: init?.body }
    calls.push(c)
    if (url === '/api/l23/ui-session') return json({ header: 'X-L23-UI-Session', secret: 'sek' })
    if (url === '/api/jobs' && c.method === 'GET') return json({ jobs: [] })
    return handler(c) ?? json({ ok: true })
  }))
})
afterEach(() => { cancelRights(); vi.unstubAllGlobals() })

const specOf = (c: Call) => JSON.parse((c.body as FormData).get('spec') as string) as { batch: { request: Record<string, any> }[] }
const submits = () => calls.filter((c) => c.url === '/api/jobs' && c.method === 'POST')
const entry = (request: Record<string, unknown>, params: Record<string, unknown> = {}): JobBatchEntry => ({ request, takes: 1, save: { title: 'My song', lyrics: '', style: '', params } })
const coverAudio = new File([new Uint8Array(10)], 'ref.wav', { type: 'audio/wav' })

describe('rights helpers', () => {
  it('needsSourceRights mirrors the backend rule', () => {
    expect(needsSourceRights({ prompt: 'x' }, false)).toBe(false)
    expect(needsSourceRights({ prompt: 'x' }, true)).toBe(true)
    for (const task_type of ['cover', 'repaint', 'lego', 'complete', 'extract']) expect(needsSourceRights({ task_type }, false)).toBe(true)
    expect(needsSourceRights({ task_type: 'text2music' }, false)).toBe(false)
    expect(needsSourceRights({ continue_from: 7 }, false)).toBe(true)
  })
  it('finds the source track and builds the attestation', () => {
    expect(sourceTrackId({ continue_from: 7 }, {})).toBe(7)
    expect(sourceTrackId({}, { ref_track_id: 3 })).toBe(3)
    expect(sourceTrackId({}, {})).toBeNull()
    expect(attestation(' Asha ', 'licensed', 4)).toEqual({ basis: 'attested', attested: true, holder: 'Asha [licensed]', rights_basis: 'licensed', track_id: 4 })
  })
  it('recognises the backend refusal', () => {
    expect(isRightsRequired(new ApiError('m', 403, 'RIGHTS_REQUIRED'))).toBe(true)
    expect(isRightsRequired(new ApiError('m', 400, 'INVALID_INPUT'))).toBe(false)
    expect(isRightsRequired(new Error('x'))).toBe(false)
  })
})

describe('SourceRightsDialog', () => {
  it('needs holder + confirmation, then resolves with the attestation', async () => {
    const w = mountWith(SourceRightsDialog)
    const p = askSourceRights({ subject: 'ref.wav', use: 'cover' })
    await flushPromises()
    const send = document.body.querySelector<HTMLButtonElement>('button[type=submit]')!
    expect(document.body.textContent).toContain('ref.wav')
    expect(send.disabled).toBe(true)
    const holder = document.body.querySelector<HTMLInputElement>('input[type=text]')!
    holder.value = 'Asha'; holder.dispatchEvent(new Event('input'))
    await flushPromises()
    expect(send.disabled).toBe(true) // not confirmed yet
    const box = document.body.querySelector<HTMLInputElement>('input[type=checkbox]')!
    box.checked = true; box.dispatchEvent(new Event('change'))
    await flushPromises()
    expect(send.disabled).toBe(false)
    send.click()
    expect(await p).toMatchObject({ basis: 'attested', attested: true, holder: 'Asha [own_recording]' })
    await flushPromises()
    expect(rightsDialog.open).toBe(false)
    w.unmount()
  })
  it('the dialog role sits on a div that contains the form (a form may not carry role=dialog)', async () => {
    const w = mountWith(SourceRightsDialog)
    const p = askSourceRights({ subject: 'x', use: 'stems' })
    await flushPromises()
    const dlg = document.body.querySelector('[role=dialog]')!
    expect(dlg.tagName).toBe('DIV')
    expect(dlg.getAttribute('aria-modal')).toBe('true')
    expect(dlg.querySelector('form')).not.toBeNull()
    cancelRights(); await p
    w.unmount()
  })
  it('cancel resolves null', async () => {
    const w = mountWith(SourceRightsDialog)
    const p = askSourceRights({ subject: 'x', use: 'stems' })
    await flushPromises()
    ;[...document.body.querySelectorAll('button')].find((b) => b.textContent === en.sourceRights.cancel)!.click()
    expect(await p).toBeNull()
    w.unmount()
  })
  it('shows the Bangla strings', async () => {
    const w = mountWith(SourceRightsDialog, {}, 'bn')
    void askSourceRights({ subject: 'x', use: 'cover' })
    await flushPromises()
    expect(document.body.textContent).toContain(bn.sourceRights.title)
    expect(document.body.textContent).toContain(bn.sourceRights.use.cover)
    w.unmount()
  })
})

describe('genQueue.submit and source rights', () => {
  it('a text job sends no rights and no trust header', async () => {
    handler = (c) => (c.url === '/api/jobs' ? json({ jobs: [job()] }) : undefined)
    await useGenQueueStore().submit('ace_step', [entry({ prompt: 'x' })])
    expect(submits()).toHaveLength(1)
    expect(specOf(submits()[0]).batch[0].request.source_rights).toBeUndefined()
    expect(calls.some((c) => c.url === '/api/l23/ui-session')).toBe(false)
  })
  it('a cover without attestation opens the dialog and sends nothing; cancel refuses', async () => {
    const p = useGenQueueStore().submit('ace_step', [entry({ task_type: 'cover' })], coverAudio, 'ref.wav')
    await flushPromises()
    expect(rightsDialog.open).toBe(true)
    expect(submits()).toHaveLength(0)
    cancelRights()
    await expect(p).rejects.toBeInstanceOf(RightsDeclinedError)
    expect(submits()).toHaveLength(0)
  })
  it('with the attestation the job carries source_rights and the session header', async () => {
    handler = (c) => (c.url === '/api/jobs' ? json({ jobs: [job()] }) : undefined)
    const w = mountWith(SourceRightsDialog)
    const p = useGenQueueStore().submit('ace_step', [entry({ task_type: 'cover' })], coverAudio, 'ref.wav')
    await flushPromises()
    const holder = document.body.querySelector<HTMLInputElement>('input[type=text]')!
    holder.value = 'Asha'; holder.dispatchEvent(new Event('input'))
    const box = document.body.querySelector<HTMLInputElement>('input[type=checkbox]')!
    box.checked = true; box.dispatchEvent(new Event('change'))
    await flushPromises()
    document.body.querySelector<HTMLButtonElement>('button[type=submit]')!.click()
    expect(await p).toHaveLength(1)
    const sent = submits()[0]
    expect(specOf(sent).batch[0].request.source_rights).toMatchObject({ basis: 'attested', attested: true, holder: 'Asha [own_recording]' })
    expect(sent.headers['X-L23-UI-Session']).toBe('sek')
    w.unmount()
  })
  it('a continued track is declared own_generated without a question', async () => {
    handler = (c) => (c.url === '/api/jobs' ? json({ jobs: [job()] }) : undefined)
    await useGenQueueStore().submit('yue2', [entry({ continue_from: 9, continue_seconds: 30 })])
    expect(rightsDialog.open).toBe(false)
    expect(specOf(submits()[0]).batch[0].request.source_rights).toEqual({ basis: 'own_generated', track_id: 9 })
  })
  it('an uploaded track refused as own_generated is asked for an attestation and retried', async () => {
    let n = 0
    handler = (c) => (c.url === '/api/jobs' ? (n++ === 0 ? rightsError('track 9 is an uploaded/external file; it cannot be declared own_generated') : json({ jobs: [job()] })) : undefined)
    const w = mountWith(SourceRightsDialog)
    const p = useGenQueueStore().submit('yue2', [entry({ continue_from: 9 })])
    await flushPromises()
    expect(rightsDialog.open).toBe(true)
    const holder = document.body.querySelector<HTMLInputElement>('input[type=text]')!
    holder.value = 'Asha'; holder.dispatchEvent(new Event('input'))
    const box = document.body.querySelector<HTMLInputElement>('input[type=checkbox]')!
    box.checked = true; box.dispatchEvent(new Event('change'))
    await flushPromises()
    document.body.querySelector<HTMLButtonElement>('button[type=submit]')!.click()
    await p
    expect(submits()).toHaveLength(2)
    expect(specOf(submits()[1]).batch[0].request.source_rights).toMatchObject({ basis: 'attested', track_id: 9 })
    w.unmount()
  })
  it('a refusal after the attestation is reported with a clear message', async () => {
    handler = (c) => (c.url === '/api/jobs' ? rightsError('an attestation needs attested=true') : undefined)
    const w = mountWith(SourceRightsDialog)
    const p = useGenQueueStore().submit('ace_step', [entry({ task_type: 'repaint' })], coverAudio, 'ref.wav')
    p.catch(() => undefined)
    await flushPromises()
    document.body.querySelector<HTMLInputElement>('input[type=text]')!.value = 'Asha'
    document.body.querySelector<HTMLInputElement>('input[type=text]')!.dispatchEvent(new Event('input'))
    const box = document.body.querySelector<HTMLInputElement>('input[type=checkbox]')!
    box.checked = true; box.dispatchEvent(new Event('change'))
    await flushPromises()
    document.body.querySelector<HTMLButtonElement>('button[type=submit]')!.click()
    await expect(p).rejects.toThrow(/no rights confirmation|rights confirmation/i)
    w.unmount()
  })
})

describe('tracks: stems and download', () => {
  it('withTrackRights asks once, records the attestation with the trusted header and repeats', async () => {
    let n = 0
    const w = mountWith(SourceRightsDialog)
    const p = withTrackRights(5, 'stems', '#5', async () => { if (n++ === 0) throw new ApiError('uploaded', 403, 'RIGHTS_REQUIRED'); return 'ok' })
    await flushPromises()
    const holder = document.body.querySelector<HTMLInputElement>('input[type=text]')!
    holder.value = 'Asha'; holder.dispatchEvent(new Event('input'))
    const box = document.body.querySelector<HTMLInputElement>('input[type=checkbox]')!
    box.checked = true; box.dispatchEvent(new Event('change'))
    await flushPromises()
    document.body.querySelector<HTMLButtonElement>('button[type=submit]')!.click()
    expect(await p).toBe('ok')
    const post = calls.find((c) => c.url === '/api/l23/source-rights')!
    expect(post.headers['X-L23-UI-Session']).toBe('sek')
    expect(JSON.parse(post.body as string)).toMatchObject({ track_id: 5, attested: true })
    w.unmount()
  })
  it('withTrackRights lets other errors through and declines on cancel', async () => {
    await expect(withTrackRights(5, 'stems', '#5', async () => { throw new ApiError('boom', 500) })).rejects.toThrow('boom')
    const p = withTrackRights(5, 'stems', '#5', async () => { throw new ApiError('uploaded', 403, 'RIGHTS_REQUIRED') })
    p.catch(() => undefined)
    await flushPromises()
    cancelRights()
    await expect(p).rejects.toBeInstanceOf(RightsDeclinedError)
  })
})

describe('style conditioning in a job', () => {
  const cond = { caption: 'warm pads', bpm: 105, keyscale: 'C Major', frozen_profiles: [{ profile_id: 'p'.repeat(32), revision: 3, weight: 1 }], warnings: [] }
  it('fills empty fields and freezes the profile revision with the take', () => {
    const [e] = applyStyleConditioning('ace_step', [entry({ prompt: 'lofi' })], cond)
    expect(e.request).toMatchObject({ prompt: 'lofi, warm pads', bpm: 105, key_scale: 'C Major' })
    expect(e.save.params.style_profiles).toEqual([{ profile_id: 'p'.repeat(32), revision: 3, weight: 1 }])
    const [k] = applyStyleConditioning('ace_step', [entry({ prompt: 'x', bpm: 90, key_scale: 'A minor' })], cond)
    expect(k.request).toMatchObject({ bpm: 90, key_scale: 'A minor' })
    expect(applyStyleConditioning('ace_music', [entry({ caption: 'c' })], cond)[0].request).toMatchObject({ caption: 'c, warm pads', keyscale: 'C Major' })
    expect(applyStyleConditioning('ace_step', [entry({ sample_mode: true, sample_query: 'rain' })], cond)[0].request).toMatchObject({ sample_query: 'rain, warm pads' })
    expect(applyStyleConditioning('ace_step', [entry({})], null)[0].request).toEqual({})
  })
  it('genQueue.submit sends the applied conditioning', async () => {
    handler = (c) => (c.url === '/api/jobs' ? json({ jobs: [job()] }) : undefined)
    useStyleConditioningStore().set(cond)
    await useGenQueueStore().submit('ace_step', [entry({ prompt: 'lofi' })])
    const r = specOf(submits()[0]).batch[0].request
    expect(r.prompt).toBe('lofi, warm pads')
  })
})

describe('library search api', () => {
  it('pages through /api/library/search', async () => {
    handler = (c) => {
      if (!c.url.startsWith('/api/library/search')) return undefined
      const off = Number(new URL(c.url, 'http://x').searchParams.get('offset'))
      return json({ data: [{ id: off + 1 }, { id: off + 2 }], total: 4, offset: off, limit: 2, next_offset: off === 0 ? 2 : null })
    }
    const ids = await searchLibraryIds('lofi rain')
    expect([...ids]).toEqual([1, 2, 3, 4])
    expect(calls.filter((c) => c.url.startsWith('/api/library/search')).map((c) => c.url)[0]).toContain('q=lofi%20rain')
  })
})

describe('StyleProfilePanel recorder (REF-002)', () => {
  it('records, uploads the WAV to /api/style/recordings and makes a profile from it', async () => {
    const wav = new Blob([new Uint8Array(100)], { type: 'audio/wav' })
    class FakeRecorder { async start() { /* mic open */ } stop() { return Promise.resolve({ wav, durationS: 4, sampleRate: 48000 }) } cancel() { /* */ } }
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: async () => ({}) } })
    vi.stubGlobal('MediaRecorder', FakeRecorder)
    vi.spyOn(await import('../../src/utils/voiceRecorder'), 'VoiceRecorder').mockImplementation(FakeRecorder as never)
    const rec = { id: 'r'.repeat(32), source: 'mic', duration_sec: 4, created_at: '' }
    let listed = false
    handler = (c) => {
      if (c.url === '/api/style/recordings' && c.method === 'POST') { listed = true; return json({ recording: rec }, 201) }
      if (c.url === '/api/style/recordings') return json({ items: listed ? [rec] : [] })
      if (c.url === '/api/style/profiles') return json({ items: [] })
      if (c.url === '/api/style/profiles/from-recording') return json({ profile: {} }, 201)
      return undefined
    }
    const w = mountWith(StyleProfilePanel)
    await flushPromises()
    const buttons = () => w.findAll('button')
    await buttons().find((b) => b.text() === 'Record')!.trigger('click')
    await flushPromises()
    await buttons().find((b) => b.text() === 'Stop and save')!.trigger('click')
    await flushPromises()
    const post = calls.find((c) => c.url === '/api/style/recordings' && c.method === 'POST')!
    const fd = post.body as FormData
    expect(fd.get('source')).toBe('mic')
    expect((fd.get('audio') as File).name).toBe('hum.wav')
    expect(w.text()).toContain('Microphone, 4 s')
    const texts = w.findAll('input[type=text]')
    await texts[1].setValue('hum profile'); await texts[2].setValue('Me')
    await w.findAll('input[type=checkbox]').at(-1)!.setValue(true)
    await buttons().find((b) => b.text().startsWith('Save profile from the chosen'))!.trigger('click')
    await flushPromises()
    const from = calls.find((c) => c.url === '/api/style/profiles/from-recording')!
    expect(JSON.parse(from.body as string)).toMatchObject({ recording_id: rec.id, name: 'hum profile', attestation: { rights_holder: 'Me', basis: 'own_recording', confirmed: true } })
    w.unmount()
  })
})
