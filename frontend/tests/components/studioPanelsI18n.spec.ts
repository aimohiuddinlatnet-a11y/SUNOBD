// B050: the Automation and Record panels of the studio dock use vue-i18n messages (editor.studioPanels.*), not hard-coded
// English. Renders the real components in en and bn: the English text is unchanged, bn shows the bn strings (machine-assisted,
// pending native review), no raw keys on screen, and en/bn have the same keys and placeholders.
import { beforeEach, describe, expect, it } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { createI18n } from 'vue-i18n'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import AutomationPanel from '../../src/components/editor/AutomationPanel.vue'
import RecordPanel from '../../src/components/editor/RecordPanel.vue'
import ArrangementPanel from '../../src/components/editor/ArrangementPanel.vue'
import { useEditorStore } from '../../src/stores/editor'

type Msgs = Record<string, unknown>
const at = (msgs: Msgs, path: string): unknown => path.split('.').reduce<unknown>((o, k) => (o as Msgs | undefined)?.[k], msgs)
const flat = (o: unknown, p = ''): Record<string, string> =>
  typeof o === 'string' ? { [p]: o } : o && typeof o === 'object' ? Object.assign({}, ...Object.entries(o as Msgs).map(([k, v]) => flat(v, p ? `${p}.${k}` : k))) : {}

function setup(locale: 'en' | 'bn') {
  const pinia = createPinia()
  setActivePinia(pinia)
  const s = useEditorStore()
  s.project.lanes = [{ id: 'l1', name: '', clips: [], settings: s.project.master as never }]
  const i18n = createI18n({ legacy: false, locale, fallbackLocale: 'en', messages: { en, bn } as never, missingWarn: false, fallbackWarn: false })
  return { pinia, i18n }
}
const mountPanel = (c: unknown, locale: 'en' | 'bn', props: Record<string, unknown> = {}) => {
  const { pinia, i18n } = setup(locale)
  return mount(c as never, { props, global: { plugins: [pinia, i18n] }, attachTo: document.body })
}
const recProps = { transport: { ctx: () => null } as never, save: async () => ({ url: '', title: '' }), register: () => undefined, countInBars: 0 }
const RAW = /studioPanels\.|editor\.studio|arrange\./

beforeEach(() => { document.body.innerHTML = '' })

describe('B050 studio dock child panels: key parity', () => {
  it('every en studioPanels key has a bn string with the same placeholders', () => {
    const fe = flat(at(en as Msgs, 'editor.studioPanels'))
    const fb = flat(at(bn as Msgs, 'editor.studioPanels'))
    expect(Object.keys(fe).length).toBeGreaterThan(60)
    expect(Object.keys(fb).sort()).toEqual(Object.keys(fe).sort())
    const ph = (s: string) => (s.match(/\{\w+\}/g) ?? []).sort().join()
    for (const k of Object.keys(fe)) {
      expect(ph(fb[k]), k).toBe(ph(fe[k]))
      expect(fb[k], k).not.toBe(fe[k])
    }
  })
})

describe('B050 AutomationPanel', () => {
  it('en: unchanged English text', async () => {
    const w = mountPanel(AutomationPanel, 'en')
    await flushPromises()
    const t = w.text()
    for (const s of ['Track', 'Parameter', 'Record automation', 'MIDI learn', 'Enable MIDI', 'Master', 'Volume', '0 points']) expect(t).toContain(s)
    expect(w.get('[data-testid="auto-lane"]').attributes('aria-label')).toBe('Automation track')
    expect(w.get('section').attributes('aria-label')).toBe('Automation')
    w.unmount()
  })
  it('bn: Bengali labels, no raw keys, no leftover English UI sentences', async () => {
    const w = mountPanel(AutomationPanel, 'bn')
    await flushPromises()
    const t = w.text()
    expect(t).not.toMatch(RAW)
    expect(t).toContain(at(bn as Msgs, 'editor.studioPanels.automation.record') as string)
    expect(t).toContain(at(bn as Msgs, 'editor.studioPanels.automation.master') as string)
    expect(t).not.toContain('Record automation')
    expect(t).not.toContain('Click the graph')
    expect(w.get('[data-testid="auto-lane"]').attributes('aria-label')).toBe(at(bn as Msgs, 'editor.studioPanels.automation.trackAria'))
    expect(w.get('[data-testid="auto-param"]').text()).toContain('ভলিউম')
    w.unmount()
  })
})

describe('B050 RecordPanel', () => {
  it('en: unchanged English intro and button', async () => {
    const w = mountPanel(RecordPanel, 'en', recProps)
    await flushPromises()
    expect(w.text()).toContain('Record a microphone or line input onto a track.')
    expect(w.get('[data-testid="enable-input"]').text()).toBe('Enable audio input')
    expect(w.get('section').attributes('aria-label')).toBe('Record audio')
    w.unmount()
  })
  it('bn: Bengali intro, button and region name, no raw keys', async () => {
    const w = mountPanel(RecordPanel, 'bn', recProps)
    await flushPromises()
    const rp = (k: string) => at(bn as Msgs, 'editor.studioPanels.record.' + k) as string
    expect(w.text()).not.toMatch(RAW)
    expect(w.text()).toContain(rp('intro'))
    expect(w.get('[data-testid="enable-input"]').text()).toBe(rp('enableInput'))
    expect(w.get('section').attributes('aria-label')).toBe(rp('region'))
    expect(w.text()).not.toContain('Record a microphone')
    w.unmount()
  })
})

describe('B050 ArrangementPanel (already keyed): no raw keys in either language', () => {
  it.each(['en', 'bn'] as const)('%s', async (loc) => {
    const w = mountPanel(ArrangementPanel, loc)
    await flushPromises()
    expect(w.text()).not.toMatch(RAW)
    expect(w.text().trim().length).toBeGreaterThan(0)
    w.unmount()
  })
})
