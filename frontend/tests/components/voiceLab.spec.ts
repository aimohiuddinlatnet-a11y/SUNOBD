// Voice Lab component tests (jsdom, real vue-i18n messages en + bn, axe-core). The backend is replaced by a fetch stub
// that returns the real L23 wire shapes; the live check against a real backend is the Playwright run (qa/evidence).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import axe from 'axe-core'
import { flushPromises } from '@vue/test-utils'
import VoiceLabPage from '../../src/views/voice/VoiceLabPage.vue'
import RuntimePanel from '../../src/components/voice/RuntimePanel.vue'
import EnrolWizard from '../../src/components/voice/EnrolWizard.vue'
import ChallengeRecorder from '../../src/components/voice/ChallengeRecorder.vue'
import ExportDialog from '../../src/components/voice/ExportDialog.vue'
import ConfirmDialog from '../../src/components/voice/ConfirmDialog.vue'
import ProfileSettings from '../../src/components/voice/ProfileSettings.vue'
import AssetList from '../../src/components/voice/AssetList.vue'
import { resetTrust, trustHeaders } from '../../src/api/l23Trust'
import { encodeWav } from '../../src/utils/voiceRecorder'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import { mountWith } from './helpers'

type Json = Record<string, unknown>
const consent = (o: Json = {}) => ({ id: 'c1', subject_name: 'Asha', kind: 'self', status: 'pending', allowed_purposes: ['preview', 'export'], allowed_projects: ['*'], commercial: false, expires_at: null, document_ref: null, ...o })
const profile = (o: Json = {}) => ({
  id: 'p1', name: 'Asha', owner: 'Asha', consent_id: 'c1', model_version: '', status: 'disabled', enrollment: 'pending', consent_revision: 1,
  pitch_shift: 0, range_low_midi: null, range_high_midi: null, created_at: '2026-12-17T00:00:00Z', deleted_at: null,
  consent: { id: 'c1', kind: 'self', status: 'approved', expires_at: null, allowed_purposes: ['preview', 'export'], allowed_projects: ['*'], commercial: false, revoked_at: null },
  challenges: [], assets: [], models: [], jobs: [], outputs: [], ...o,
})
const runtimes = { items: [{ runtime: 'seed_vc', licence: 'GPL-3.0', gpl: true, available: false, tasks: ['voice_convert'], missing: ['owner approval for the GPL-3.0 runtime', 'weight seed-vc.pt (not approved/downloaded)'] }], task_runtime: { voice_convert: 'seed_vc' } }

interface Call { url: string; method: string; headers: Record<string, string>; body?: unknown }
let calls: Call[] = []
let routes: Array<[RegExp, string, (c: Call) => { status?: number; body: unknown }]> = []
function stub() {
  calls = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    const c: Call = { url, method: (init.method ?? 'GET').toUpperCase(), headers: (init.headers ?? {}) as Record<string, string>, body: typeof init.body === 'string' ? JSON.parse(init.body) : init.body }
    calls.push(c)
    const sess: typeof routes[number] = [/\/api\/l23\/ui-session$/, 'POST', () => ({ body: { header: 'X-Session-Test', secret: 's3cret' } })]
    const r = [...routes, sess].find(([re, m]) => re.test(url) && m === c.method)
    const out = r ? r[2](c) : { status: 404, body: { error: { code: 'INVALID_INPUT', message: 'no route ' + url, hint: '' } } }
    return new Response(JSON.stringify(out.body), { status: out.status ?? 200 })
  }))
}
const l23err = (code: string, message: string, hint = '', status = 403) => ({ status, body: { schema_version: 1, error: { code, message, hint } } })
const noContrast = { rules: { 'color-contrast': { enabled: false } } }
async function expectNoAxe(el: Element) {
  const r = await axe.run(el as HTMLElement, noContrast as never)
  expect(r.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.html).join(' | ')}`)).toEqual([])
}

beforeEach(() => { resetTrust(); routes = []; stub() })
afterEach(() => { vi.unstubAllGlobals() })

describe('voice locale', () => {
  const keys = (o: Json, p = ''): string[] => Object.entries(o).flatMap(([k, v]) => (v && typeof v === 'object' ? keys(v as Json, p + k + '.') : [p + k]))
  it('Bangla carries every English voiceLab key and adds none', () => {
    const e = keys((en as Json).voiceLab as Json).sort(), b = keys((bn as Json).voiceLab as Json).sort()
    expect(b).toEqual(e)
  })
})

describe('RuntimePanel', () => {
  it('shows NOT_AVAILABLE with the missing items and never an available state', async () => {
    const w = mountWith(RuntimePanel, { items: runtimes.items, taskRuntime: runtimes.task_runtime, error: '' })
    expect(w.text()).toContain('NOT_AVAILABLE')
    expect(w.text()).toContain('weight seed-vc.pt')
    expect(w.text()).not.toContain('Available')
    expect(w.text()).toContain('no audio is simulated')
    await expectNoAxe(w.element)
  })
})

describe('RuntimePanel disabled gate (VOX-006..010)', () => {
  it('states weights not installed/approved and offers no way to start conversion or training', async () => {
    const items = [{ runtime: 'rvc', licence: 'MIT', available: false, state: 'weights_not_installed', state_label: 'x', tasks: ['voice_train', 'voice_infer'], missing: ['owner approval for the MIT runtime', 'weight hubert_base (MIT, 189507909 bytes, not approved/downloaded)'] }]
    const w = mountWith(RuntimePanel, { items, taskRuntime: { voice_train: 'rvc' }, error: '' })
    expect(w.text()).toContain('Weights not installed/approved')
    expect(w.text()).toContain('cannot be started')
    expect(w.findAll('button')).toHaveLength(0)
    const { voiceApi } = await import('../../src/api/voice')
    expect(Object.keys(voiceApi).filter((k) => /job|train|convert|infer|submit/i.test(k))).toEqual([])
    await expectNoAxe(w.element)
  })
})

describe('EnrolWizard', () => {
  it('records a pending consent, lets a named reviewer approve (trusted header from l23Trust only), then creates the profile', async () => {
    routes = [
      [/\/api\/l23\/consents$/, 'POST', () => ({ status: 201, body: { consent: consent() } })],
      [/\/consents\/c1\/review$/, 'POST', () => ({ body: { consent: consent({ status: 'approved' }) } })],
      [/\/voice\/profiles$/, 'POST', () => ({ status: 201, body: { profile: profile() } })],
    ]
    const w = mountWith(EnrolWizard)
    await expectNoAxe(w.element)
    await w.find('#vl-c-subject').setValue('Asha')
    await w.find('#vl-c-projects').setValue('p-1, p-2')
    await w.find('#vl-c-expiry').setValue('2027-06-01T10:00')
    await w.find('form').trigger('submit')
    await flushPromises()
    const create = calls.find((c) => c.url.endsWith('/consents'))!
    expect(create.body).toMatchObject({ subject_name: 'Asha', kind: 'self', allowed_projects: ['p-1', 'p-2'], commercial: false })
    expect((create.body as Json).expires_at).toMatch(/^2027-06-01T/)
    expect(create.headers).not.toMatchObject(await trustHeaders())
    expect(w.text()).toContain('pending review')
    const approve = w.findAll('button').find((b) => b.text() === 'Approve')!
    expect(approve.attributes('disabled')).toBeDefined()
    await w.find('#vl-wz-reviewer').setValue('Rina')
    await approve.trigger('click')
    await flushPromises()
    expect(calls.find((c) => c.url.includes('/review'))!.headers).toMatchObject(await trustHeaders())
    await w.find('form').trigger('submit')
    await flushPromises()
    expect(w.emitted('created')![0]).toEqual(['p1'])
  })

  it('a collaborator consent cannot be approved without a document reference', async () => {
    routes = [[/\/api\/l23\/consents$/, 'POST', () => ({ status: 201, body: { consent: consent({ kind: 'collaborator' }) } })]]
    const w = mountWith(EnrolWizard)
    await w.find('#vl-c-subject').setValue('Rafi')
    await w.find('#vl-c-kind').setValue('collaborator')
    await w.find('#vl-c-projects').setValue('p-1')
    await w.find('form').trigger('submit')
    await flushPromises()
    await w.find('#vl-wz-reviewer').setValue('Rina')
    const approve = () => w.findAll('button').find((b) => b.text() === 'Approve')!
    expect(approve().attributes('disabled')).toBeDefined()
    await w.find('#vl-wz-doc').setValue('DOC-77')
    expect(approve().attributes('disabled')).toBeUndefined()
  })

  it('shows a translated reason and the code when the backend refuses', async () => {
    routes = [[/\/api\/l23\/consents$/, 'POST', () => l23err('INVALID_INPUT', 'expires_at must be an ISO-8601 timestamp', '', 400)]]
    const w = mountWith(EnrolWizard, {}, 'bn')
    await w.find('#vl-c-subject').setValue('Asha')
    await w.find('#vl-c-projects').setValue('x')
    await w.find('form').trigger('submit')
    await flushPromises()
    expect(w.find('[role=alert]').text()).toContain('অনুরোধের কিছু অংশ সঠিক নয়')
    expect(w.find('[role=alert]').text()).toContain('INVALID_INPUT')
  })
})

describe('ChallengeRecorder', () => {
  const issuedAt = () => new Date(Date.now() + 600_000).toISOString()
  it('shows the Bangla phrase with lang=bn and a 10 minute timer; jsdom has no microphone so recording is refused honestly', async () => {
    routes = [[/\/challenge$/, 'POST', (c) => ({ status: 201, body: { challenge: { id: 'ch1', profile_id: 'p1', phrase: 'আকাশ নদী ১২৩৪ গান ফুল', language: (c.body as Json).language, expires_at: issuedAt() } } })]]
    const w = mountWith(ChallengeRecorder, { profile: profile() })
    await w.find('#vl-ch-lang').setValue('bn')
    await w.findAll('button').find((b) => b.text() === 'Get a phrase')!.trigger('click')
    await flushPromises()
    const p = w.find('[data-testid=challenge-phrase]')
    expect(p.attributes('lang')).toBe('bn')
    expect(p.text()).toContain('১২৩৪')
    expect(w.find('[role=timer]').text()).toMatch(/Valid for (9|10):\d\d/)
    expect(w.text()).toContain('cannot record from a microphone')
    expect(w.findAll('button').find((b) => b.text() === 'Record')!.attributes('disabled')).toBeDefined()
    await expectNoAxe(w.element)
    w.unmount()
  })
  it('a revoked voice cannot start a challenge', () => {
    const w = mountWith(ChallengeRecorder, { profile: profile({ status: 'revoked' }) })
    expect(w.text()).toContain('revoked or deleted')
    expect(w.find('#vl-ch-lang').exists()).toBe(false)
  })
})

describe('ProfileSettings', () => {
  it('refuses fractions and out-of-range values before sending, sends integers when valid', async () => {
    routes = [[/\/settings$/, 'PATCH', () => ({ body: { profile: profile() } })]]
    const w = mountWith(ProfileSettings, { profile: profile() })
    const save = () => w.find('button[type=submit]')
    await w.find('#vl-set-shift').setValue('2.5')
    expect(save().attributes('disabled')).toBeDefined()
    expect(w.find('[role=alert]').exists()).toBe(true)
    await w.find('#vl-set-shift').setValue('30')
    expect(save().attributes('disabled')).toBeDefined()
    await w.find('#vl-set-shift').setValue('-3')
    await w.find('#vl-set-low').setValue('48')
    await w.find('#vl-set-high').setValue('72')
    expect(w.text()).toContain('(C3)')
    await w.find('form').trigger('submit')
    await flushPromises()
    expect(calls.find((c) => c.method === 'PATCH')!.body).toEqual({ pitch_shift: -3, range_low_midi: 48, range_high_midi: 72 })
    await expectNoAxe(w.element)
  })
})

describe('AssetList', () => {
  it('lists recordings with their quality report and warnings', async () => {
    const a = { id: 'a1', role: 'sample', source: 'upload', take_id: 't', sha256: 'abcdef0123456789', sample_rate: 44100, channels: 1, duration_s: 5, status: 'active', created_at: 'x' }
    const q = { sample_rate: 44100, channels: 1, bits: 16, duration_s: 5, peak_dbfs: -3.1, rms_dbfs: -20, clip_fraction: 0.002, silence_fraction: 0.1, warnings: ['clipping detected'] }
    const w = mountWith(AssetList, { profile: profile({ assets: [a] }), qualities: { a1: q } })
    expect(w.find('[data-testid=quality-report]').text()).toContain('-3.1 dBFS')
    expect(w.text()).toContain('Clipping detected.')
    await expectNoAxe(w.element)
  })
})

describe('ExportDialog', () => {
  const out = { id: 'o1abcdefgh', job_id: 'j', status: 'unpublished', sha256: 's', consent_revision: 1, created_at: 'x', exported_at: null }
  it('shows the blocked reason, code and hint when the backend refuses', async () => {
    routes = [[/\/outputs\/o1abcdefgh\/export$/, 'POST', () => l23err('RIGHTS_REQUIRED', 'consent does not allow commercial use', 'Ask for a new consent.')]]
    const w = mountWith(ExportDialog, { open: true, profile: profile({ status: 'active', outputs: [out] }) })
    await w.find('input[type=checkbox]').setValue(true)
    await w.findAll('button').find((b) => b.text() === 'Export')!.trigger('click')
    await flushPromises()
    const b = w.find('[data-testid=export-blocked]')
    expect(b.text()).toContain('consent does not allow commercial use')
    expect(b.text()).toContain('RIGHTS_REQUIRED')
    expect(b.text()).toContain('Ask for a new consent.')
    expect(w.find('[data-testid=export-scope]').text()).toContain('[!]')
    expect(calls.find((c) => c.url.endsWith('/export'))!.headers).toMatchObject(await trustHeaders())
    await expectNoAxe(document.body)
  })
  it('shows provenance for an allowed library track check and says nothing was exported', async () => {
    routes = [[/\/export-check\?/, 'GET', () => ({ body: { ok: true, track_id: 7, voice: true, provenance: { voice_profile_id: 'p1', consent_id: 'c1' } } })]]
    const w = mountWith(ExportDialog, { open: true, profile: profile({ status: 'active' }) })
    await w.find('input[value=output]').setValue(true)
    expect(w.text()).toContain('no outputs')
    await w.find('input[value=track]').setValue(true)
    await w.find('#vl-ex-track').setValue('7')
    await w.findAll('button').find((b) => b.text() === 'Check')!.trigger('click')
    await flushPromises()
    expect(w.find('[data-testid=provenance-json]').text()).toContain('"consent_id": "c1"')
    expect(w.text()).toContain('nothing was exported')
  })
})

describe('ConfirmDialog', () => {
  it('delete needs the typed name; Escape cancels', async () => {
    const w = mountWith(ConfirmDialog, { open: true, title: 'Delete?', body: 'b', confirmLabel: 'Delete', requireText: 'Asha' })
    const del = () => w.findAll('button').find((b) => b.text() === 'Delete')!
    expect(del().attributes('disabled')).toBeDefined()
    await w.find('#vl-cf-type').setValue('Asha')
    expect(del().attributes('disabled')).toBeUndefined()
    await del().trigger('click')
    expect(w.emitted('confirm')).toHaveLength(1)
    await w.find('[role=dialog]').trigger('keydown', { key: 'Escape' })
    expect(w.emitted('cancel')).toBeTruthy()
    await expectNoAxe(document.body)
  })
})

describe('VoiceLabPage', () => {
  function pageRoutes(p = profile()) {
    routes = [
      [/\/voice\/runtimes$/, 'GET', () => ({ body: runtimes })],
      [/\/api\/l23\/voice-profiles$/, 'GET', () => ({ body: { items: [p] } })],
      [/\/voice\/profiles\/p1$/, 'GET', () => ({ body: { profile: p } })],
      [/\/consents\/c1\/revoke$/, 'POST', () => ({ body: { consent_id: 'c1', jobs_to_cancel: [], jobs_cancelled: [] } })],
      [/\/voice\/profiles\/p1$/, 'DELETE', () => ({ body: { ok: true } })],
    ]
  }
  for (const loc of ['en', 'bn'] as const) {
    it(`lists voices, shows NOT_AVAILABLE runtimes and passes axe (${loc})`, async () => {
      pageRoutes()
      const w = mountWith(VoiceLabPage, {}, loc)
      await flushPromises()
      expect(w.find('[data-testid=profile-list]').text()).toContain('Asha')
      expect(w.text()).toContain('NOT_AVAILABLE')
      await w.find('[data-testid=profile-list] button').trigger('click')
      await flushPromises()
      expect(w.find('[data-testid=activation-checks]').exists()).toBe(true)
      await expectNoAxe(w.element)
    })
  }
  it('revoke asks first, then calls the consent revoke endpoint; delete needs the name', async () => {
    pageRoutes()
    const w = mountWith(VoiceLabPage)
    await flushPromises()
    await w.find('[data-testid=profile-list] button').trigger('click')
    await flushPromises()
    await w.findAll('button').find((b) => b.text() === 'Revoke consent')!.trigger('click')
    expect(calls.some((c) => c.url.includes('/revoke'))).toBe(false)
    await w.findAll('button').find((b) => b.text() === 'Revoke')!.trigger('click')
    await flushPromises()
    expect(calls.some((c) => c.url.includes('/consents/c1/revoke') && c.method === 'POST')).toBe(true)
    await w.findAll('button').find((b) => b.text() === 'Delete voice')!.trigger('click')
    const del = w.findAll('button').find((b) => b.text() === 'Delete')!
    expect(del.attributes('disabled')).toBeDefined()
    await w.find('#vl-cf-type').setValue('Asha')
    await del.trigger('click')
    await flushPromises()
    const d = calls.find((c) => c.method === 'DELETE')!
    expect(d.headers).toMatchObject(await trustHeaders())
  })
  it('a backend that is down is reported, not hidden', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('network') }))
    const w = mountWith(VoiceLabPage)
    await flushPromises()
    expect(w.text()).toContain('backend did not answer')
  })
})

describe('encodeWav', () => {
  it('writes a 16-bit mono PCM header with the right sizes', async () => {
    const b = encodeWav(new Float32Array([0, 0.5, -0.5, 1]), 16000)
    expect(b.size).toBe(44 + 8)
    const buf = await new Promise<ArrayBuffer>((res) => { const r = new FileReader(); r.onload = () => res(r.result as ArrayBuffer); r.readAsArrayBuffer(b) })
    const v = new DataView(buf)
    expect(String.fromCharCode(v.getUint8(0), v.getUint8(1), v.getUint8(2), v.getUint8(3))).toBe('RIFF')
    expect(v.getUint16(20, true)).toBe(1)
    expect(v.getUint32(24, true)).toBe(16000)
    expect(v.getInt16(46, true)).toBe(16383)
  })
})

describe('ActivationPanel', () => {
  it('sends the challenge decision words the backend accepts (verify / reject) and then activates', async () => {
    const ActivationPanel = (await import('../../src/components/voice/ActivationPanel.vue')).default
    routes = [
      [/\/challenges\/ch1\/review$/, 'POST', () => ({ body: { challenge: { id: 'ch1', status: 'verified' } } })],
      [/\/profiles\/p1\/activate$/, 'POST', () => ({ body: { profile: profile({ status: 'active' }) } })],
    ]
    const rec = { id: 'ch1', language: 'en', issued_at: 'x', expires_at: 'y', status: 'recorded', verified_by: null, verified_at: null }
    const w = mountWith(ActivationPanel, { profile: profile({ consent: { ...profile().consent, status: 'approved' }, challenges: [rec] }), challengeAssetId: null })
    await w.find('#vl-act-reviewer').setValue('Rina')
    await w.findAll('button').find((b) => b.text() === 'Verify challenge')!.trigger('click')
    await flushPromises()
    expect(calls.find((c) => c.url.includes('/challenges/ch1/review'))!.body).toEqual({ decision: 'verify', reviewer: 'Rina' })
    await w.setProps({ profile: profile({ consent: { ...profile().consent, status: 'approved' }, challenges: [{ ...rec, status: 'verified', verified_by: 'Rina' }] }) })
    await w.findAll('button').find((b) => b.text() === 'Activate profile')!.trigger('click')
    await flushPromises()
    expect(calls.find((c) => c.url.endsWith('/activate'))!.body).toEqual({ reviewer: 'Rina' })
    await expectNoAxe(w.element)
  })
})

describe('l23Trust', () => {
  it('takes the header name and secret from the bootstrap answer; a refused bootstrap becomes a typed error, not a silent unsigned call', async () => {
    const { voiceApi } = await import('../../src/api/voice')
    routes = [[/\/api\/l23\/ui-session$/, 'POST', () => l23err('RIGHTS_REQUIRED', 'only issued to the served UI')]]
    await expect(voiceApi.remove('p1')).rejects.toMatchObject({ code: 'RIGHTS_REQUIRED' })
    expect(calls.some((c) => c.url.includes('/voice/profiles/p1'))).toBe(false)
    resetTrust()
    routes = [[/\/voice\/profiles\/p1$/, 'DELETE', () => ({ body: { ok: true } })]]
    await voiceApi.remove('p1')
    expect(calls.find((c) => c.method === 'DELETE')!.headers).toEqual({ 'X-Session-Test': 's3cret' })
  })
})
