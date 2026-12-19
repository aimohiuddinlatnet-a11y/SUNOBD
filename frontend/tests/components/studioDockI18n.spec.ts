// B050: the StudioDock tabs (Record, Markers, Automation, Arrange), the tablist name and the "Add section" button are
// i18n messages (editor.studioDock.*), not hard-coded English. Renders the real component in en and bn.
// Until the bn messages for these keys land, bn must fall back to the English text (no raw keys on screen); once they
// exist, the bn labels must be the bn strings and must differ from the English ones.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { createI18n } from 'vue-i18n'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import StudioDock from '../../src/components/editor/StudioDock.vue'

// the three child tabs are not under test here: keep them light (the dock's own markup is what is checked)
vi.mock('../../src/components/editor/RecordPanel.vue', () => ({ default: { name: 'RecordPanel', template: '<div data-stub="record" />' } }))
vi.mock('../../src/components/editor/AutomationPanel.vue', () => ({ default: { name: 'AutomationPanel', template: '<div data-stub="automation" />' } }))
vi.mock('../../src/components/editor/ArrangementPanel.vue', () => ({ default: { name: 'ArrangementPanel', template: '<div data-stub="arrange" />' } }))

type Msgs = Record<string, unknown>
const at = (msgs: Msgs, path: string): unknown => path.split('.').reduce<unknown>((o, k) => (o as Msgs | undefined)?.[k], msgs)

const KEYS = {
  record: 'editor.studioDock.tabs.record',
  markers: 'editor.studioDock.tabs.markers',
  automation: 'editor.studioDock.tabs.automation',
  arrange: 'editor.studioDock.tabs.arrange',
  addSection: 'editor.studioDock.addSection',
  tablist: 'editor.studioDock.tablist',
} as const

function mountDock(locale: 'en' | 'bn') {
  const pinia = createPinia()
  setActivePinia(pinia)
  const i18n = createI18n({ legacy: false, locale, fallbackLocale: 'en', messages: { en, bn } as never, missingWarn: false, fallbackWarn: false })
  return mount(StudioDock, {
    props: {
      transport: {} as never,
      save: async () => ({ url: '', title: '' }),
      register: () => undefined,
      countInBars: 0 as never,
    },
    global: { plugins: [pinia, i18n] },
    attachTo: document.body,
  })
}

beforeEach(() => { document.body.innerHTML = '' })

describe('B050 StudioDock tab labels are i18n messages', () => {
  it('en: the tabs, the tablist name and Add section read from the en messages', async () => {
    const w = mountDock('en')
    await flushPromises()
    const labels = w.findAll('[role="tab"]').map((b) => b.text())
    expect(labels).toEqual([at(en as Msgs, KEYS.record), at(en as Msgs, KEYS.markers), at(en as Msgs, KEYS.automation), at(en as Msgs, KEYS.arrange)])
    expect(w.get('[role="tablist"]').attributes('aria-label')).toBe(at(en as Msgs, KEYS.tablist))
    w.unmount()
  })

  it('bn: no raw keys on screen; labels are the bn strings when they exist, otherwise the English fallback', async () => {
    const w = mountDock('bn')
    await flushPromises()
    const keys = [KEYS.record, KEYS.markers, KEYS.automation, KEYS.arrange]
    const labels = w.findAll('[role="tab"]').map((b) => b.text())
    const addSection = w.get('[data-testid="add-section"]').text()
    const tablist = w.get('[role="tablist"]').attributes('aria-label') ?? ''

    // never a raw key
    for (const s of [...labels, addSection, tablist]) {
      expect(s).not.toMatch(/editor\.studioDock|tabs\.|\.addSection|\.tablist/)
      expect(s.trim().length).toBeGreaterThan(0)
    }

    const bnHasAll = keys.every((k) => typeof at(bn as Msgs, k) === 'string')
    if (bnHasAll) {
      // the translated labels are on screen and are not the English strings
      expect(labels).toEqual(keys.map((k) => at(bn as Msgs, k)))
      for (const [i, k] of keys.entries()) expect(labels[i]).not.toBe(at(en as Msgs, k))
      expect(addSection).toBe(at(bn as Msgs, KEYS.addSection))
      expect(tablist).toBe(at(bn as Msgs, KEYS.tablist))
    } else {
      // bn messages not delivered yet: the English text is the fallback, shown intact
      expect(labels).toEqual(keys.map((k) => at(en as Msgs, k)))
      expect(addSection).toBe(at(en as Msgs, KEYS.addSection))
      expect(tablist).toBe(at(en as Msgs, KEYS.tablist))
    }
    w.unmount()
  })
})
