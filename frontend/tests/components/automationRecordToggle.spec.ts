// Defect: the "Record automation" toggle stayed pressed after playback stopped when nothing had been touched.
import { describe, expect, it } from 'vitest'
import { nextTick } from 'vue'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import AutomationPanel from '../../src/components/editor/AutomationPanel.vue'
import { useEditorStore } from '../../src/stores/editor'

describe('AutomationPanel record toggle', () => {
  it('pops back when the transport stops, touched or not', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    const s = useEditorStore()
    s.project.lanes = [{ id: 'l1', name: 'a', clips: [], settings: s.project.master as never }]
    const w = mount(AutomationPanel as never, { global: { plugins: [pinia] }, attachTo: document.body })
    const btn = () => w.find('[data-testid="auto-record"]')
    await btn().trigger('click')
    expect(btn().attributes('aria-pressed')).toBe('true')
    s.playing = true; await nextTick()
    s.playing = false; await nextTick()
    expect(btn().attributes('aria-pressed')).toBe('false')
    w.unmount()
  })
})
