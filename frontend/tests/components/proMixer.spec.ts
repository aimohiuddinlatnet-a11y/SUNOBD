// Component tests: the in-app assistant (plan -> confirm -> undo, wrong-hash refusal) and the pro mixer panel, mounted for
// real in jsdom with the real editor store and the real en / bn messages.
import { beforeEach, describe, expect, it } from 'vitest'
import { mount, flushPromises as flush } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { i18n } from './helpers'
import AssistantPanel from '../../src/components/editor/AssistantPanel.vue'
import ProMixerPanel from '../../src/components/editor/ProMixerPanel.vue'
import { useEditorStore } from '../../src/stores/editor'
import { defaultChannelSettings } from '../../src/audio/mixerEngine'
import { OP_NAMES, projectRevision } from '../../src/audio/mixPro/assistantOps'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import type { TimelineLane } from '../../src/audio/timelineTypes'

function lane(id: string, name: string, clips: unknown[] = []): TimelineLane {
  return { id, name, clips, settings: defaultChannelSettings() } as unknown as TimelineLane
}
function seed() {
  const pinia = createPinia()
  setActivePinia(pinia)
  const store = useEditorStore()
  store.newProject()
  store.project.lanes = [
    lane('l-drums', 'Drums', [{ id: 'c1', sourceLabel: 'kick', sourceUrl: 'u', timelineStart: 0, trimStart: 0, trimEnd: 8 }]),
    lane('l-bass', 'Bass'),
  ]
  store.commitSnapshot()
  return { pinia, store }
}
/** Waits for real asynchronous work (SHA-256 runs off the main thread) as well as the microtask queue. */
async function flushPromises(): Promise<void> {
  for (let i = 0; i < 6; i++) { await flush(); await new Promise((r) => setTimeout(r, 15)) }
}
const mountAssistant = (pinia: ReturnType<typeof createPinia>, locale: 'en' | 'bn' = 'en') =>
  mount(AssistantPanel, { global: { plugins: [i18n(locale), pinia] }, attachTo: document.body })

async function say(w: ReturnType<typeof mountAssistant>, text: string) {
  await w.get('[data-testid=assistant-input]').setValue(text)
  await w.get('[data-testid=assistant-send]').trigger('click')
  await flushPromises()
}

describe('assistant chat panel', () => {
  beforeEach(() => { document.body.innerHTML = '' })

  it('shows a plan first and changes nothing until Confirm; Confirm is one undo step and Undo restores the project exactly', async () => {
    const { pinia, store } = seed()
    const before = JSON.stringify(store.project)
    const revBefore = await projectRevision(store.project)
    const historyBefore = store.history.length
    const w = mountAssistant(pinia)
    await say(w, 'mute the drums; set the tempo to 96')
    expect(w.find('[data-testid=assistant-plan]').exists()).toBe(true)
    const lines = w.findAll('[data-testid=assistant-plan-line]').map((l) => l.text())
    expect(lines).toEqual(['Mute "Drums"', 'Set the tempo to 96 BPM'])
    expect(JSON.stringify(store.project)).toBe(before)
    expect(store.history.length).toBe(historyBefore)

    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await flushPromises()
    expect(store.project.lanes[0].settings.muted).toBe(true)
    expect(store.project.bpm).toBe(96)
    expect(store.history.length).toBe(historyBefore + 1)
    expect(w.find('[data-testid=assistant-applied]').exists()).toBe(true)

    await w.get('[data-testid=assistant-undo]').trigger('click')
    await flushPromises()
    expect(await projectRevision(store.project)).toBe(revBefore)
    expect(store.historyIndex).toBe(historyBefore - 1)
    expect(w.text()).toContain('Undone.')
  })

  it('refuses a wrong confirmation hash, a stale project, a second use, and a cancelled plan; the project is untouched', async () => {
    const { pinia, store } = seed()
    const w = mountAssistant(pinia)
    await say(w, 'mute the bass')
    const vm = w.vm as unknown as { confirm(id: string, hash: string): Promise<boolean> }
    const planId = (w.findAll('[data-testid=assistant-plan]').length, (w.vm as unknown as { $: { setupState: { msgs: { plan?: { id: string; hash: string } }[] } } }).$.setupState.msgs.find((m) => m.plan)!.plan!)
    const before = JSON.stringify(store.project)
    expect(await vm.confirm(planId.id, 'a'.repeat(64))).toBe(false)
    await flushPromises()
    expect(w.find('[data-testid=assistant-refused]').text()).toContain('does not match')
    expect(JSON.stringify(store.project)).toBe(before)
    // the project changes after the plan was made: the plan is stale
    store.project.bpm = 100
    expect(await vm.confirm(planId.id, planId.hash)).toBe(false)
    await flushPromises()
    expect(w.findAll('[data-testid=assistant-refused]').at(-1)!.text()).toContain('changed after this plan')
    expect(store.project.lanes[1].settings.muted).toBe(false)
    store.project.bpm = 120
    // a good confirmation, then the same plan again
    expect(await vm.confirm(planId.id, planId.hash)).toBe(true)
    expect(store.project.lanes[1].settings.muted).toBe(true)
    expect(await vm.confirm(planId.id, planId.hash)).toBe(false)
    // cancel
    await say(w, 'set the tempo to 80')
    await w.findAll('[data-testid=assistant-cancel]').at(-1)!.trigger('click')
    await flushPromises()
    expect(store.project.bpm).toBe(120)
    expect(w.findAll('[data-testid=assistant-confirm]').length).toBe(0)
  })

  it('Undo refuses when the project was edited after the plan (it would undo something else)', async () => {
    const { pinia, store } = seed()
    const w = mountAssistant(pinia)
    await say(w, 'pan the bass left 50%')
    await w.get('[data-testid=assistant-confirm]').trigger('click')
    await flushPromises()
    expect(store.project.lanes[1].settings.pan).toBe(-0.5)
    store.project.lanes[0].settings.volume = 0.4
    store.commitSnapshot()
    await w.get('[data-testid=assistant-undo]').trigger('click')
    await flushPromises()
    expect(store.project.lanes[1].settings.pan).toBe(-0.5)
    expect(store.project.lanes[0].settings.volume).toBe(0.4)
    expect(w.text()).toContain("editor's Undo")
  })

  it('what it cannot do is answered, not planned; unsafe operations are refused', async () => {
    const { pinia, store } = seed()
    const w = mountAssistant(pinia)
    await say(w, 'make it sound better')
    expect(w.find('[data-testid=assistant-problem]').text()).toContain('cannot turn')
    expect(w.find('[data-testid=assistant-plan]').exists()).toBe(false)
    await say(w, '[{"op":"rename_lane","lane_id":"l-bass","name":"C:\\\\Windows\\\\win.ini"}]')
    expect(w.findAll('[data-testid=assistant-refused]').at(-1)!.text()).toMatch(/path or URL|not allowed/)
    await say(w, '[{"op":"run_shell","cmd":"dir"}]')
    expect(w.find('[data-testid=assistant-plan]').exists()).toBe(false)
    expect(store.project.lanes[1].name).toBe('Bass')
  })

  it('renders in Bangla and every operation has a sentence in English and Bangla', async () => {
    const { pinia } = seed()
    const w = mountAssistant(pinia, 'bn')
    await say(w, 'mute the drums')
    expect(w.get('[data-testid=assistant-plan]').text()).toContain('পরিকল্পনা')
    expect(w.get('[data-testid=assistant-plan-line]').text()).toContain('মিউট')
    const hasOp = (m: unknown, op: string) => { const o = (m as { assistantChat: { op: Record<string, unknown> } }).assistantChat.op[op]; return typeof o === 'string' || (typeof o === 'object' && o !== null && 'on' in o && 'off' in o) }
    for (const op of OP_NAMES) { expect(hasOp(en, op), `en ${op}`).toBe(true); expect(hasOp(bn, op), `bn ${op}`).toBe(true) }
  })
})

describe('pro mixer panel', () => {
  beforeEach(() => { document.body.innerHTML = ''; window.localStorage.clear() })
  function mountPanel(locale: 'en' | 'bn' = 'en') {
    const { pinia, store } = seed()
    store.selectedLaneId = 'l-drums'
    const calls: { on: boolean }[] = []
    let onMeter: ((m: never) => void) | null = null
    const engine = { setProMeter: (on: boolean, cb?: (m: never) => void) => { calls.push({ on }); onMeter = cb ?? null }, resetProMeter: () => {} }
    const w = mount(ProMixerPanel, { props: { engine: engine as never }, global: { plugins: [i18n(locale), pinia] }, attachTo: document.body })
    return { w, store, calls, meter: (m: unknown) => onMeter?.(m as never) }
  }
  async function open(w: ReturnType<typeof mountPanel>['w']) {
    const d = w.get('details').element as HTMLDetailsElement
    d.open = true
    d.dispatchEvent(new Event('toggle'))
    await flushPromises()
  }

  it('is closed and silent by default (no meter, no project state); opening it turns the meter on, closing turns it off', async () => {
    const { w, store, calls } = mountPanel()
    expect(store.project.proMix).toBeUndefined()
    expect(calls).toEqual([])
    await open(w)
    expect(calls.at(-1)).toEqual({ on: true })
    expect(store.project.proMix).toBeUndefined()
    const d = w.get('details').element as HTMLDetailsElement
    d.open = false; d.dispatchEvent(new Event('toggle')); await flushPromises()
    expect(calls.at(-1)).toEqual({ on: false })
  })

  it('shows the loudness / true-peak readings it is given', async () => {
    const { w, meter } = mountPanel()
    await open(w)
    expect(w.get('[data-testid=lufs-i]').text()).toContain('-inf')
    meter({ m: -22.96, s: -23.1, i: -23.04, tp: -1.234, sp: -2, gr: -3.2 })
    await flushPromises()
    expect(w.get('[data-testid=lufs-m]').text()).toBe('-23.0 LUFS')
    expect(w.get('[data-testid=lufs-i]').text()).toBe('-23.0 LUFS')
    expect(w.get('[data-testid=true-peak]').text()).toBe('-1.23 dBTP')
  })

  it('edits land in project.proMix as one undo step each: gate, sidechain source, insert order, bypass, bus, route, limiter', async () => {
    const { w, store } = mountPanel()
    await open(w)
    const h0 = store.history.length
    await w.get('[data-testid=gate-on]').setValue(true)
    expect(store.project.proMix!.lanes['l-drums'].gate.enabled).toBe(true)
    expect(store.history.length).toBe(h0 + 1)
    await w.get('[data-testid=sc-on]').setValue(true)
    await w.get('[data-testid=sc-source]').setValue('l-bass')
    expect(store.project.proMix!.lanes['l-drums'].sidechain.sourceLaneId).toBe('l-bass')
    await w.get('[data-testid=down-filter]').trigger('click')
    expect(store.project.proMix!.lanes['l-drums'].insertOrder.slice(0, 2)).toEqual(['bitcrush', 'filter'])
    await w.get('[data-testid=bypass-eq]').setValue(true)
    expect(store.project.proMix!.lanes['l-drums'].bypass).toEqual({ eq: true })
    await w.get('[data-testid=add-bus]').trigger('click')
    expect(store.project.proMix!.buses.map((b) => b.id)).toEqual(['bus1'])
    await w.get('[data-testid=route]').setValue('bus1')
    expect(store.project.proMix!.lanes['l-drums'].route).toBe('bus1')
    await w.get('[data-testid=limiter-on]').setValue(true)
    expect(store.project.proMix!.master.limiter.enabled).toBe(true)
    // undo walks back one edit at a time
    store.undo()
    expect(store.project.proMix!.master.limiter.enabled).toBe(false)
    store.undo(); store.undo()
    expect(store.project.proMix!.buses).toEqual([])
  })

  it('the built-in master limiter is on by default and the panel can switch it off (comparison opt-in)', async () => {
    const { w, store } = mountPanel()
    await open(w)
    const box = w.get('[data-testid=builtin-limiter-on]')
    expect((box.element as HTMLInputElement).checked).toBe(true)
    await box.setValue(false)
    expect(store.project.proMix!.master.builtInLimiter).toBe(false)
    store.undo()
    expect(store.project.proMix?.master.builtInLimiter ?? true).toBe(true)
  })

  it('a sidechain cannot make a loop through the panel: the source list leaves out the lane itself', async () => {
    const { w } = mountPanel()
    await open(w)
    await w.get('[data-testid=sc-on]').setValue(true)
    const opts = w.get('[data-testid=sc-source]').findAll('option').map((o) => o.element.getAttribute('value'))
    expect(opts).toEqual(['', 'l-bass'])
  })

  it('presets: save, change the mix, load restores it; a bad file is refused; the impulse picker refuses a text file', async () => {
    const { w, store } = mountPanel()
    await open(w)
    store.project.lanes[0].settings.volume = 0.6
    store.project.lanes[1].settings.pan = 0.25
    await w.get('[data-testid=preset-name]').setValue('Verse mix')
    await w.get('[data-testid=preset-save]').trigger('click')
    expect(w.get('[data-testid=pro-notice]').text()).toContain('Verse mix')
    store.project.lanes[0].settings.volume = 1
    store.project.lanes[1].settings.pan = 0
    await w.get('[data-testid=preset-select]').setValue('Verse mix')
    await w.get('[data-testid=preset-load]').trigger('click')
    expect(store.project.lanes[0].settings.volume).toBe(0.6)
    expect(store.project.lanes[1].settings.pan).toBe(0.25)
    expect(w.get('[data-testid=pro-notice]').text()).toContain('2 track(s) matched')
    // a file that is not a preset
    const bad = new File(['{"hello":1}'], 'x.json', { type: 'application/json' })
    const inp = w.get('[data-testid=preset-file]').element as HTMLInputElement
    Object.defineProperty(inp, 'files', { value: [bad], configurable: true })
    await w.get('[data-testid=preset-file]').trigger('change')
    await flushPromises()
    expect(w.get('[data-testid=pro-notice]').text()).toContain('not a valid mixer preset')
    // a text file as an impulse response
    const txt = new File(['this is not audio'], 'ir.wav', { type: 'audio/wav' })
    const ir = w.get('[data-testid=ir-file]').element as HTMLInputElement
    Object.defineProperty(ir, 'files', { value: [txt], configurable: true })
    await w.get('[data-testid=ir-file]').trigger('change')
    await flushPromises()
    expect(w.get('[data-testid=pro-notice]').text()).toContain('not an audio file')
    expect(store.project.proMix?.ir ?? null).toBeNull()
  })

  it('is available in Bangla', async () => {
    const { w } = mountPanel('bn')
    await open(w)
    expect(w.text()).toContain('মাস্টার চেইন')
    expect(w.text()).toContain('মোমেন্টারি')
  })
})
