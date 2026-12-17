// Component tests: plans queued by the user's own Claude client (assistant inbox). The backend is a stub of fetch (the real
// router is tested in backend/tests/test_assistant_inbox.py and mcp/tests/test_assistant_inbox_tools.py); the panel, the
// store and the plan / confirm / undo code are real. No Claude session is involved: NOT VERIFIED WITH A LIVE CLAUDE SESSION.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { mount, flushPromises as flush } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { i18n } from './helpers'
import AssistantPanel from '../../src/components/editor/AssistantPanel.vue'
import { useEditorStore } from '../../src/stores/editor'
import { defaultChannelSettings } from '../../src/audio/mixerEngine'
import { projectRevision } from '../../src/audio/mixPro/assistantOps'
import type { TimelineLane } from '../../src/audio/timelineTypes'

const lane = (id: string, name: string, clips: unknown[] = []) => ({ id, name, clips, settings: defaultChannelSettings() }) as unknown as TimelineLane
function seed() {
  const pinia = createPinia()
  setActivePinia(pinia)
  const store = useEditorStore()
  store.newProject()
  store.project.lanes = [lane('l-drums', 'Drums', [{ id: 'c1', sourceLabel: 'kick', sourceUrl: 'u', timelineStart: 0, trimStart: 0, trimEnd: 8 }]), lane('l-bass', 'Bass')]
  store.commitSnapshot()
  return { pinia, store }
}
async function flushPromises(): Promise<void> { for (let i = 0; i < 6; i++) { await flush(); await new Promise((r) => setTimeout(r, 15)) } }

interface Call { method: string; url: string; body: any }
let calls: Call[]
let waiting: any[]
function stubBackend() {
  calls = []
  waiting = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    calls.push({ method, url, body: init?.body ? JSON.parse(String(init.body)) : null })
    const ok = (o: unknown) => new Response(JSON.stringify(o), { status: 200, headers: { 'content-type': 'application/json' } })
    if (url.endsWith('/inbox')) { const out = waiting; waiting = []; return ok({ plans: out }) }
    return ok({ ok: true })
  }))
}
const resolutions = () => calls.filter((c) => c.url.includes('/resolve')).map((c) => [c.url.split('/plans/')[1].split('/')[0], c.body.state])
const mountPanel = (pinia: ReturnType<typeof createPinia>) => mount(AssistantPanel, { global: { plugins: [i18n('en'), pinia] }, attachTo: document.body })
async function enable(w: ReturnType<typeof mountPanel>, share = false) {
  await w.get('[data-testid=assistant-claude-accept]').setValue(true)
  if (share) await w.get('[data-testid=assistant-claude-share]').setValue(true)
  await flushPromises()
}
async function deliver(w: ReturnType<typeof mountPanel>, entry: any) {
  waiting.push(entry)
  await (w.vm as unknown as { pollInbox(): Promise<void> }).pollInbox()
  await flushPromises()
}

describe('assistant inbox: plans from the user\'s Claude client', () => {
  beforeEach(() => { document.body.innerHTML = ''; stubBackend() })
  afterEach(() => { vi.unstubAllGlobals() })

  it('is off by default: no request is made and the unverified notice is shown', async () => {
    const { pinia } = seed()
    const w = mountPanel(pinia)
    await flushPromises()
    expect(calls).toEqual([])
    expect(w.get('[data-testid=assistant-claude-unverified]').text()).toContain('NOT VERIFIED WITH A LIVE CLAUDE SESSION')
    expect(w.get('[data-testid=assistant-claude-box]').text()).toContain('calls no language model')
    w.unmount()
  })

  it('reports the revision (no names) when switched on, names only when the outline is shared, and stops on switch-off', async () => {
    const { pinia, store } = seed()
    const w = mountPanel(pinia)
    await enable(w)
    const ctx = calls.find((c) => c.url.endsWith('/context'))!
    expect(ctx.body.revision).toBe(await projectRevision(store.project))
    expect(JSON.stringify(ctx.body)).not.toContain('Drums')
    await w.get('[data-testid=assistant-claude-share]').setValue(true)
    await flushPromises()
    expect(JSON.stringify(calls.filter((c) => c.url.endsWith('/context')).pop()!.body)).toContain('Drums')
    await w.get('[data-testid=assistant-claude-accept]').setValue(false)
    await flushPromises()
    expect(calls.some((c) => c.url.endsWith('/listening') && c.body.accepting === false)).toBe(true)
    w.unmount()
  })

  it('shows a Claude plan with its summary; nothing changes until Confirm; Confirm is one undo step; Undo restores', async () => {
    const { pinia, store } = seed()
    const w = mountPanel(pinia)
    await enable(w)
    const before = JSON.stringify(store.project)
    const rev = await projectRevision(store.project)
    const history = store.history.length
    await deliver(w, { id: 'ib_1', summary: 'mute the drums and slow down', ops: [{ op: 'set_lane_muted', lane_id: 'l-drums', muted: true }, { op: 'set_tempo', bpm: 90 }], base_revision: rev })
    expect(w.get('[data-testid=assistant-from-claude]').text()).toContain('mute the drums and slow down')
    expect(w.findAll('[data-testid=assistant-plan-line]').map((l) => l.text())).toEqual(['Mute "Drums"', 'Set the tempo to 90 BPM'])
    expect(JSON.stringify(store.project)).toBe(before)
    expect(store.history.length).toBe(history)
    expect(resolutions()).toEqual([])
    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await flushPromises()
    expect(store.project.lanes[0].settings.muted).toBe(true)
    expect(store.project.bpm).toBe(90)
    expect(store.history.length).toBe(history + 1)
    expect(resolutions()).toEqual([['ib_1', 'applied']])
    await w.get('[data-testid=assistant-undo]').trigger('click')
    await flushPromises()
    expect(await projectRevision(store.project)).toBe(rev)
    w.unmount()
  })

  it('a plan that is rejected changes nothing and tells the backend', async () => {
    const { pinia, store } = seed()
    const w = mountPanel(pinia)
    await enable(w)
    const before = JSON.stringify(store.project)
    await deliver(w, { id: 'ib_2', summary: '', ops: [{ op: 'set_tempo', bpm: 150 }], base_revision: null })
    await w.get('[data-testid=assistant-cancel]').trigger('click')
    await flushPromises()
    expect(JSON.stringify(store.project)).toBe(before)
    expect(resolutions()).toEqual([['ib_2', 'rejected']])
    expect(w.find('[data-testid=assistant-confirm]').exists()).toBe(false)
    w.unmount()
  })

  it('refuses a plan made for an older revision, an unknown op and an out-of-range value, applying nothing', async () => {
    const { pinia, store } = seed()
    const w = mountPanel(pinia)
    await enable(w)
    const before = JSON.stringify(store.project)
    await deliver(w, { id: 'ib_3', summary: '', ops: [{ op: 'set_tempo', bpm: 100 }], base_revision: 'e'.repeat(64) })
    await deliver(w, { id: 'ib_4', summary: '', ops: [{ op: 'run_shell', cmd: 'del *' }], base_revision: null })
    await deliver(w, { id: 'ib_5', summary: '', ops: [{ op: 'set_tempo', bpm: 9999 }], base_revision: null })
    expect(w.findAll('[data-testid=assistant-claude-refused]').length).toBe(3)
    expect(w.find('[data-testid=assistant-plan]').exists()).toBe(false)
    expect(JSON.stringify(store.project)).toBe(before)
    expect(resolutions()).toEqual([['ib_3', 'stale'], ['ib_4', 'invalid'], ['ib_5', 'invalid']])
    w.unmount()
  })

  it('a project edited between preview and Confirm makes the Claude plan stale: nothing applied, backend told', async () => {
    const { pinia, store } = seed()
    const w = mountPanel(pinia)
    await enable(w)
    await deliver(w, { id: 'ib_6', summary: '', ops: [{ op: 'set_tempo', bpm: 80 }], base_revision: null })
    store.project.bpm = 133
    store.commitSnapshot()
    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await flushPromises()
    expect(store.project.bpm).toBe(133)
    expect(w.find('[data-testid=assistant-refused]').exists()).toBe(true)
    expect(resolutions()).toEqual([['ib_6', 'stale']])
    w.unmount()
  })

  it('a wrong confirmation hash is refused for a Claude plan as for a typed one', async () => {
    const { pinia, store } = seed()
    const w = mountPanel(pinia)
    await enable(w)
    await deliver(w, { id: 'ib_7', summary: '', ops: [{ op: 'set_tempo', bpm: 70 }], base_revision: null })
    const vm = w.vm as unknown as { confirm(id: string, h: string): Promise<boolean>; $: { setupState: { msgs: { plan?: { id: string; source?: string } }[] } } }
    const plan = vm.$.setupState.msgs.find((m) => m.plan)!.plan!
    expect(plan.source).toBe('claude')
    expect(await vm.confirm(plan.id, 'f'.repeat(64))).toBe(false)
    await flushPromises()
    expect(store.project.bpm).not.toBe(70)
    expect(w.get('[data-testid=assistant-refused]').text()).toContain('does not match')
    expect(resolutions()).toEqual([])   // a wrong hash is not a decision: the plan stays open for the right Confirm
    w.unmount()
  })

  it('the same inbox entry delivered twice makes one card', async () => {
    const { pinia } = seed()
    const w = mountPanel(pinia)
    await enable(w)
    const entry = { id: 'ib_8', summary: '', ops: [{ op: 'set_tempo', bpm: 100 }], base_revision: null }
    await deliver(w, entry)
    await deliver(w, entry)
    expect(w.findAll('[data-testid=assistant-plan]').length).toBe(1)
    w.unmount()
  })
})
