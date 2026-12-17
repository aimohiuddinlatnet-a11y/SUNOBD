// Automation graph and ruler markers (DAW-020, DAW-011): rendering and keyboard editing in jsdom.
import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import AutomationEditor from '../../src/components/editor/AutomationEditor.vue'
import MarkerRuler from '../../src/components/editor/MarkerRuler.vue'

describe('AutomationEditor', () => {
  const points = [{ t: 0, v: 1 }, { t: 2, v: 0.5 }, { t: 4, v: 0 }]
  it('draws a point per automation point and a curve', () => {
    const w = mount(AutomationEditor, { props: { points, param: 'volume', duration: 8, playhead: 1 } })
    expect(w.findAll('[data-testid=automation-point]')).toHaveLength(3)
    expect(w.find('polyline').exists()).toBe(true)
  })
  it('Delete removes the focused point, arrows move it', async () => {
    const w = mount(AutomationEditor, { props: { points, param: 'volume', duration: 8, playhead: 0 } })
    const pts = w.findAll('[data-testid=automation-point]')
    await pts[1].trigger('keydown', { key: 'Delete' })
    expect((w.emitted('change')![0][0] as unknown[]).length).toBe(2)
    await pts[1].trigger('keydown', { key: 'ArrowRight' })
    const moved = w.emitted('change')![1][0] as { t: number }[]
    expect(moved[1].t).toBeCloseTo(2.1, 5)
  })
  it('a disabled graph edits nothing', async () => {
    const w = mount(AutomationEditor, { props: { points, param: 'pan', duration: 8, playhead: 0, disabled: true } })
    await w.findAll('[data-testid=automation-point]')[0].trigger('keydown', { key: 'Delete' })
    expect(w.emitted('change')).toBeUndefined()
  })
})

describe('MarkerRuler', () => {
  const markers = [{ id: 'a', t: 1, name: 'Verse' }, { id: 'b', t: 5, name: 'Chorus', section: true }]
  it('places a flag at t * pxPerSecond with its name', () => {
    const w = mount(MarkerRuler, { props: { markers, pxPerSecond: 40 } })
    const flags = w.findAll('[data-testid=ruler-marker]')
    expect(flags).toHaveLength(2)
    expect((flags[1].element as HTMLElement).style.left).toBe('200px')
    expect(flags[0].text()).toContain('Verse')
  })
  it('Enter seeks, Delete removes', async () => {
    const w = mount(MarkerRuler, { props: { markers, pxPerSecond: 40 } })
    const f = w.findAll('[data-testid=ruler-marker]')[0]
    await f.trigger('keydown', { key: 'Enter' })
    await f.trigger('keydown', { key: 'Delete' })
    expect(w.emitted('seek')![0]).toEqual([1])
    expect(w.emitted('remove')![0]).toEqual(['a'])
  })
})
