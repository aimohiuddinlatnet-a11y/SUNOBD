// generate_clip (DAW-027 / STU-035) through the real AssistantPanel, plan store, editor store and genQueue store.
// The backend is a stub of fetch: the job queue, the GPU and the engine are NOT exercised here (real 5090 evidence is
// recorded separately); the ops come from a deterministic scripted plan, NOT a live Claude session. No audio is made here.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { mount, flushPromises as flush } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { i18n } from './helpers'
import AssistantPanel from '../../src/components/editor/AssistantPanel.vue'
import { useEditorStore } from '../../src/stores/editor'
import { useGenQueueStore } from '../../src/stores/genQueue'
import { defaultChannelSettings } from '../../src/audio/mixerEngine'
import { projectRevision } from '../../src/audio/mixPro/assistantOps'
import { buildGenerateEntry, clipForTake, specOf } from '../../src/audio/mixPro/generateClip'
import { needsSourceRights } from '../../src/api/sourceRights'
import type { TimelineLane } from '../../src/audio/timelineTypes'

const lane = (id: string, name: string, extra: Record<string, unknown> = {}) => ({ id, name, clips: [], settings: defaultChannelSettings(), ...extra }) as unknown as TimelineLane
function seed() {
  const pinia = createPinia()
  setActivePinia(pinia)
  const store = useEditorStore()
  store.newProject()
  store.project.lanes = [lane('l-vox', 'Vox'), lane('l-keys', 'Keys', { kind: 'instrument' })]
  store.commitSnapshot()
  return { pinia, store, genq: useGenQueueStore() }
}
async function settle(): Promise<void> { for (let i = 0; i < 6; i++) { await flush(); await new Promise((r) => setTimeout(r, 10)) } }
interface Call { method: string; url: string; spec?: any }
let calls: Call[]
let submitStatus = 200
let waiting: any[] = []
const job = (over: Record<string, unknown> = {}) => ({
  id: 41, engine: 'ace_step', status: 'queued', batch_id: 'b', batch_index: 0, takes: 1, title: 'x', stage: null, progress: null, error: null,
  created_at: '', started_at: null, finished_at: null, request: {}, save: {}, tracks: [], ...over,
})
function stubBackend() {
  calls = []
  submitStatus = 200
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    const call: Call = { method, url }
    if (init?.body instanceof FormData) call.spec = JSON.parse(String(init.body.get('spec')))
    calls.push(call)
    const respond = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status, headers: { 'content-type': 'application/json' } })
    if (url.endsWith('/inbox')) { const out = waiting; waiting = []; return respond({ plans: out }) }
    if (url.endsWith('/api/jobs') && method === 'POST') return submitStatus === 200 ? respond({ jobs: [job()] }) : respond({ error: { code: 'ENGINE_UNAVAILABLE', message: 'engine not installed' } }, submitStatus)
    if (url.includes('/cancel')) return respond(job({ status: 'cancelled' }))
    if (url.endsWith('/api/jobs')) return respond({ jobs: [] })
    return respond({ ok: true })
  }))
}
const GEN = { op: 'generate_clip', lane_id: 'l-vox', new_clip_id: 'gen1', timeline_start: 4, prompt: 'warm lo-fi piano loop', duration: 20 }
const TAKE = { id: 7, model: 'ace_step', created_at: '', title: 'warm lo-fi piano loop', lyrics: '', seed: null, duration_ms: 19800, wall_ms: null, params: {}, filename: 't.wav', audio_url: '/api/tracks/7/audio', abc_url: null, stems: null, midi: null, favorite: false }
const mountPanel = (pinia: ReturnType<typeof createPinia>) => mount(AssistantPanel, { global: { plugins: [i18n('en'), pinia] }, attachTo: document.body })

describe('generate_clip request and gates', () => {
  it('builds a text-only instrumental ace_step request that needs no source rights', () => {
    const spec = specOf({ ...GEN } as never)
    const e = buildGenerateEntry(spec, 120)
    expect(e.request).toMatchObject({ task_type: 'text2music', prompt: 'warm lo-fi piano loop', audio_duration: 20, batch_size: 1, lyrics: '[Instrumental]' })
    expect(needsSourceRights(e.request, false)).toBe(false)
    for (const k of ['continue_from', 'source_rights', 'ref_audio', 'audio_cover_strength', 'repainting_start']) expect(k in e.request).toBe(false)
    expect(e.takes).toBe(1)
  })
  it('places a take only on a valid audio lane with a free clip id; otherwise refuses and forces nothing', () => {
    const { store } = seed()
    const spec = specOf({ ...GEN } as never)
    const ok = clipForTake(store.project, spec, TAKE)
    expect('clip' in ok && ok.clip).toMatchObject({ id: 'gen1', sourceUrl: '/api/tracks/7/audio', timelineStart: 4, trimStart: 0, trimEnd: 19.8, type: 'audio' })
    expect(clipForTake(store.project, { ...spec, laneId: 'gone' }, TAKE)).toEqual({ refused: 'NO_LANE' })
    expect(clipForTake(store.project, { ...spec, laneId: 'l-keys' }, TAKE)).toEqual({ refused: 'NOTE_LANE' })
    expect(clipForTake(store.project, spec, { audio_url: '', duration_ms: 1 })).toEqual({ refused: 'NO_AUDIO' })
    ;(store.project.lanes[0] as { frozen?: boolean }).frozen = true
    expect(clipForTake(store.project, spec, TAKE)).toEqual({ refused: 'FROZEN' })
  })
})

async function enable(w: ReturnType<typeof mountPanel>) {
  await w.get('[data-testid=assistant-claude-accept]').setValue(true)
  await settle()
}
async function deliver(w: ReturnType<typeof mountPanel>, entry: any) {
  waiting.push(entry)
  await (w.vm as unknown as { pollInbox(): Promise<void> }).pollInbox()
  await settle()
}
const posts = () => calls.filter((c) => c.method === 'POST' && c.url.endsWith('/api/jobs'))

describe('generate_clip in the assistant panel: plan -> confirm -> queue -> place -> undo (scripted plan, stubbed backend)', () => {
  beforeEach(() => { document.body.innerHTML = ''; stubBackend(); waiting = [] })
  afterEach(() => { vi.unstubAllGlobals() })

  async function planned() {
    const s = seed()
    const w = mountPanel(s.pinia)
    await enable(w)
    await deliver(w, { id: 'ib_g1', summary: 'scripted: make a piano loop', ops: [GEN], base_revision: await projectRevision(s.store.project) })
    return { ...s, w }
  }

  it('nothing is queued before Confirm; Confirm queues exactly one text-only job; the finished take is placed as one undo step; Undo removes it', async () => {
    const { store, genq, w } = await planned()
    expect(w.findAll('[data-testid=assistant-plan-line]')).toHaveLength(1)
    expect(posts()).toHaveLength(0)
    const before = JSON.stringify(store.project)
    const rev0 = await projectRevision(store.project)
    const hist = store.history.length
    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await settle()
    expect(posts()).toHaveLength(1)
    expect(posts()[0].spec.engine).toBe('ace_step')
    expect(posts()[0].spec.batch[0].request).toMatchObject({ task_type: 'text2music', prompt: 'warm lo-fi piano loop' })
    expect(needsSourceRights(posts()[0].spec.batch[0].request, false)).toBe(false)
    expect(JSON.stringify(store.project)).toBe(before)        // the project does not move at Confirm
    expect(w.find('[data-testid=assistant-gen-queued]').exists()).toBe(true)
    // the engine finishes: the take arrives through the queue's own list
    genq._merge([job({ status: 'done', tracks: [TAKE] }) as never])
    await settle()
    const clips = store.project.lanes[0].clips
    expect(clips).toHaveLength(1)
    expect(clips[0]).toMatchObject({ id: 'gen1', sourceUrl: TAKE.audio_url, timelineStart: 4, trimEnd: 19.8 })
    expect(store.history.length).toBe(hist + 1)               // one undo step for the clip
    expect(w.find('[data-testid=assistant-gen-placed]').exists()).toBe(true)
    await w.get('[data-testid=assistant-gen-undo]').trigger('click')
    await settle()
    expect(store.project.lanes[0].clips).toHaveLength(0)
    expect(await projectRevision(store.project)).toBe(rev0)   // exactly the project as it was
    w.unmount()
  })

  it('Undo of the plan before the job ends cancels the job and places nothing', async () => {
    const { store, genq, w } = await planned()
    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await settle()
    await w.get('[data-testid=assistant-undo]').trigger('click')
    await settle()
    expect(calls.some((c) => c.url.includes('/api/jobs/41/cancel'))).toBe(true)
    genq._merge([job({ status: 'cancelled' }) as never])
    await settle()
    expect(store.project.lanes[0].clips).toHaveLength(0)
    w.unmount()
  })

  it('a failed job places nothing and says so; a take for a lane that is gone is refused, not forced in', async () => {
    const { store, genq, w } = await planned()
    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await settle()
    genq._merge([job({ status: 'failed', error: 'engine not installed' }) as never])
    await settle()
    expect(w.find('[data-testid=assistant-gen-failed]').text()).toContain('engine not installed')
    expect(store.project.lanes[0].clips).toHaveLength(0)
    w.unmount()
    const again = await planned()
    await again.w.get('[data-testid=assistant-confirm]').trigger('click')
    await settle()
    again.store.project.lanes = again.store.project.lanes.filter((l) => l.id !== 'l-vox')
    again.genq._merge([job({ status: 'done', tracks: [TAKE] }) as never])
    await settle()
    expect(again.w.find('[data-testid=assistant-gen-refused]').exists()).toBe(true)
    again.w.unmount()
  })

  it('a backend refusal (engine missing / queue) at submit queues nothing and places nothing', async () => {
    const { store, w } = await planned()
    submitStatus = 503
    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await settle()
    expect(w.find('[data-testid=assistant-gen-refused]').exists()).toBe(true)
    expect(store.project.lanes[0].clips).toHaveLength(0)
    w.unmount()
  })

  it('a plan on a note lane or with a second generation is refused before it can be confirmed', async () => {
    const s = seed()
    const w = mountPanel(s.pinia)
    await enable(w)
    const rev = await projectRevision(s.store.project)
    await deliver(w, { id: 'ib_g2', summary: '', ops: [{ ...GEN, lane_id: 'l-keys' }], base_revision: rev })
    await deliver(w, { id: 'ib_g3', summary: '', ops: [GEN, { ...GEN, new_clip_id: 'gen2' }], base_revision: rev })
    expect(w.findAll('[data-testid=assistant-confirm]')).toHaveLength(0)
    expect(w.findAll('[data-testid=assistant-claude-refused]')).toHaveLength(2)
    expect(posts()).toHaveLength(0)
    w.unmount()
  })
})
