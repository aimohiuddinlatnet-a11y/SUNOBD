// Component tests: the warp editor and the arrangement panel mounted with the real editor store (undo/redo included),
// real vue-i18n messages and the real pure modules. Audio is a synthetic click track (no mocked AI, no network).
import { beforeEach, describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { i18n } from './helpers'
import WarpEditorPanel from '../../src/components/editor/WarpEditorPanel.vue'
import StudioDock from '../../src/components/editor/StudioDock.vue'
import ArrangementPanel from '../../src/components/editor/ArrangementPanel.vue'
import { useEditorStore } from '../../src/stores/editor'
import { defaultChannelSettings } from '../../src/audio/mixerEngine'
import type { Clip, TimelineLane } from '../../src/audio/timelineTypes'

const SR = 16000
function clickBuffer(times: number[], seconds: number): AudioBuffer {
  const x = new Float32Array(Math.round(SR * seconds))
  for (const t of times) for (let i = 0; i < 400; i++) x[Math.round(t * SR) + i] = 0.8 * Math.exp(-i / 90) * Math.sin(i * 0.5 + 1)
  return { duration: seconds, length: x.length, numberOfChannels: 1, sampleRate: SR, getChannelData: () => x } as unknown as AudioBuffer
}
const lane = (id: string, clips: Clip[]) => ({ id, name: id, clips, settings: defaultChannelSettings() }) as unknown as TimelineLane
const mk = (over: Partial<Clip> = {}): Clip => ({ id: 'c1', sourceUrl: 'u', sourceLabel: 'loop', timelineStart: 0, trimStart: 0, trimEnd: 4, ...over })

function seed(clips: Clip[]) {
  const pinia = createPinia()
  setActivePinia(pinia)
  const store = useEditorStore()
  store.newProject()
  store.project.lanes = [lane('L1', clips)]
  store.project.bpm = 120
  store.commitSnapshot()
  return { pinia, store }
}

describe('WarpEditorPanel', () => {
  let ctx: ReturnType<typeof seed>
  const hits = [0.5, 1.2, 2.1, 3.0]
  beforeEach(() => { ctx = seed([mk()]) })
  const mountPanel = () => mount(WarpEditorPanel, { props: { clip: ctx.store.project.lanes[0].clips[0], bpm: 120, source: clickBuffer(hits, 4) }, global: { plugins: [i18n('en'), ctx.pinia] }, attachTo: document.body })
  const settle = () => new Promise((r) => setTimeout(r, 30))

  it('detects the hits, pins one on double-click, undo/redo restores it', async () => {
    const w = mountPanel()
    await settle()
    const found = w.findAll('[data-testid="warp-hit"]')
    expect(found.length).toBe(hits.length)
    await found[1].trigger('dblclick')
    const clip = ctx.store.project.lanes[0].clips[0]
    expect(clip.warpMarkers?.length).toBe(1)
    expect(Math.abs(clip.warpMarkers![0].src - 1.2)).toBeLessThan(0.02)
    expect(w.findAll('[data-testid="warp-pin"]').length).toBe(1)
    ctx.store.undo()
    expect(ctx.store.project.lanes[0].clips[0].warpMarkers).toBeUndefined()
    ctx.store.redo()
    expect(ctx.store.project.lanes[0].clips[0].warpMarkers?.length).toBe(1)
  })

  it('Warp hits to grid pins every hit; the pins land on the grid in timeline time; one undo removes them all', async () => {
    const w = mountPanel()
    await settle()
    await w.find('[data-testid="warp-to-grid"]').trigger('click')
    const clip = ctx.store.project.lanes[0].clips[0]
    expect(clip.warpMarkers!.length).toBeGreaterThanOrEqual(3)
    for (const m of clip.warpMarkers!) expect(Math.abs(m.dst / 0.5 - Math.round(m.dst / 0.5))).toBeLessThan(1e-6) // beat = 0.5 s at 120 bpm
    expect(w.find('[data-testid="warp-status"]').text()).toMatch(/Pinned \d+ hits/)
    ctx.store.undo()
    expect(ctx.store.project.lanes[0].clips[0].warpMarkers).toBeUndefined()
  })

  it('keyboard: arrows move a pin within the limits, Delete removes it, Clear empties', async () => {
    const w = mountPanel()
    await settle()
    await w.findAll('[data-testid="warp-hit"]')[1].trigger('dblclick')
    const before = ctx.store.project.lanes[0].clips[0].warpMarkers![0].dst
    await w.find('[data-testid="warp-pin"]').trigger('keydown', { key: 'ArrowRight' })
    expect(ctx.store.project.lanes[0].clips[0].warpMarkers![0].dst).toBeCloseTo(before + 0.01, 6)
    await w.find('[data-testid="warp-pin"]').trigger('keydown', { key: 'Delete' })
    expect(ctx.store.project.lanes[0].clips[0].warpMarkers).toBeUndefined()
    expect(w.text()).toContain('No pins yet')
  })

  it('is a labelled dialog and every detected hit can be pinned from the keyboard (Enter)', async () => {
    const w = mountPanel()
    await settle()
    const dlg = w.get('[data-testid="warp-editor"]')
    expect(dlg.attributes('role')).toBe('dialog')
    expect(dlg.element.tagName).toBe('DIV') // an <aside> may not carry role=dialog
    const hit = w.findAll('[data-testid="warp-hit"]')[1]
    expect(hit.attributes('tabindex')).toBe('0')
    expect(hit.attributes('aria-label')).toMatch(/Detected hit at 1\.2\d* s/)
    await hit.trigger('keydown', { key: 'Enter' })
    expect(ctx.store.project.lanes[0].clips[0].warpMarkers?.length).toBe(1)
    w.unmount()
  })

  it('Delete in the panel does not bubble to the page (the editor would also delete the selected clip)', async () => {
    const w = mountPanel()
    await settle()
    let reached = false
    const spy = () => { reached = true }
    document.addEventListener('keydown', spy)
    for (const key of ['Delete', 'Backspace']) {
      await w.findAll('[data-testid="warp-hit"]')[1].trigger('dblclick')
      await w.find('[data-testid="warp-pin"]').trigger('keydown', { key, bubbles: true })
    }
    document.removeEventListener('keydown', spy)
    expect(reached).toBe(false)
    w.unmount()
  })

  it('Follow the project tempo turns the stretch on with the clip\'s own tempo and keeps markers matched', async () => {
    ctx = seed([mk()])
    const beats = Array.from({ length: 8 }, (_, k) => 0.05 + k * 0.5)
    const w = mount(WarpEditorPanel, { props: { clip: ctx.store.project.lanes[0].clips[0], bpm: 90, source: clickBuffer(beats, 4.2) }, global: { plugins: [i18n('en'), ctx.pinia] }, attachTo: document.body })
    await settle()
    await w.find('[data-testid="warp-follow"]').trigger('click')
    const c = ctx.store.project.lanes[0].clips[0]
    expect(c.warpEnabled).toBe(true)
    expect(Math.abs((c.originalBpm ?? 0) - 120)).toBeLessThan(1)
  })

  it('shows a message when the audio is not loaded', () => {
    const w = mount(WarpEditorPanel, { props: { clip: ctx.store.project.lanes[0].clips[0], bpm: 120, source: null }, global: { plugins: [i18n('en'), ctx.pinia] } })
    expect(w.find('[data-testid="warp-needs-audio"]').exists()).toBe(true)
  })
})

describe('store.setBpm clamps odd tempos', () => {
  it('negative, zero, blank (0) and huge tempos stay within 20..999', () => {
    const { store } = seed([mk()])
    for (const [given, kept] of [[-5, 20], [0, 20], [1, 20], [999999, 999], [90.7, 90.7]] as const) { store.setBpm(given); expect(store.project.bpm).toBe(kept) }
  })
})

describe('store.setBpm keeps warp markers on their hits', () => {
  it('marker dst scales with the tempo stretch when warp is on', () => {
    const { store } = seed([mk({ warpEnabled: true, originalBpm: 100, warpMarkers: [{ src: 1, dst: 0.9 }] })])
    store.setBpm(100) // sf 1 -> 100/120 = 0.8333 at 120; at 100 it is 1
    expect(store.project.lanes[0].clips[0].warpMarkers![0].dst).toBeCloseTo(0.9 * 1 / (100 / 120), 6)
    store.undo()
    expect(store.project.lanes[0].clips[0].warpMarkers![0].dst).toBeCloseTo(0.9, 6)
  })
})

describe('StudioDock tab list', () => {
  const mountDock = () => {
    const r = seed([mk()])
    return mount(StudioDock, { props: { transport: {} as never, save: (async () => ({ url: '', title: '' })) as never, register: () => {}, countInBars: 1 as never }, global: { plugins: [i18n('en'), r.pinia] }, attachTo: document.body })
  }
  it('the tablist holds only tabs (Close sits outside), the open tab alone is tabbable, arrows move between tabs', async () => {
    const w = mountDock()
    const list = w.get('[role="tablist"]')
    expect(list.findAll('button').every((b) => b.attributes('role') === 'tab')).toBe(true)
    expect(list.findAll('[role="tab"]').map((b) => b.attributes('tabindex'))).toEqual(['0', '-1', '-1', '-1'])
    await list.get('[data-testid="tab-record"]').trigger('keydown', { key: 'ArrowRight' })
    expect(w.get('[data-testid="tab-markers"]').attributes('aria-selected')).toBe('true')
    await list.get('[data-testid="tab-markers"]').trigger('keydown', { key: 'End' })
    expect(w.get('[data-testid="tab-arrange"]').attributes('aria-selected')).toBe('true')
    await list.get('[data-testid="tab-arrange"]').trigger('keydown', { key: 'ArrowRight' })
    expect(w.get('[data-testid="tab-record"]').attributes('aria-selected')).toBe('true') // wraps round
    w.unmount()
  })
})

describe('ArrangementPanel', () => {
  function arranged() {
    const c = (id: string, s: number): Clip => mk({ id, timelineStart: s, trimEnd: 8 })
    const r = seed([c('A', 0), c('B', 8), c('C', 16)])
    r.store.project.markers = [{ id: 'm1', t: 0, name: 'Intro', section: true }, { id: 'm2', t: 8, name: 'Verse', section: true }, { id: 'm3', t: 16, name: 'Chorus', section: true }]
    r.store.commitSnapshot()
    return r
  }
  const mountP = (r: ReturnType<typeof seed>) => mount(ArrangementPanel, { global: { plugins: [i18n('en'), r.pinia] }, attachTo: document.body })
  const starts = (r: ReturnType<typeof seed>): number[] => r.store.project.lanes[0].clips.map((c) => c.timelineStart).sort((a, b) => a - b)

  it('counts clips with the right plural ("1 clip", "2 clips")', async () => {
    const r = arranged()
    const w = mountP(r)
    const text = w.findAll('[data-testid="arrange-row"]').map((x) => x.text())
    expect(text.every((x) => x.includes('· 1 clipMove') && !x.includes('1 clips'))).toBe(true)
    w.unmount()
  })

  it('lists the sections; Duplicate inserts a copy, ripples, and is one undo step', async () => {
    const r = arranged()
    const w = mountP(r)
    expect(w.findAll('[data-testid="arrange-row"]').length).toBe(3)
    await w.findAll('[data-testid="arrange-duplicate"]')[1].trigger('click')
    expect(starts(r)).toEqual([0, 8, 16, 24])
    expect(r.store.project.markers!.map((m) => [m.name, m.t])).toEqual([['Intro', 0], ['Verse', 8], ['Verse 2', 16], ['Chorus', 24]])
    r.store.undo()
    expect(starts(r)).toEqual([0, 8, 16])
    expect(r.store.project.markers!.length).toBe(3)
    r.store.redo()
    expect(starts(r)).toEqual([0, 8, 16, 24])
  })

  it('Move later swaps sections; Delete closes the gap', async () => {
    const r = arranged()
    const w = mountP(r)
    await w.findAll('[data-testid="arrange-later"]')[0].trigger('click')
    expect(r.store.project.markers!.filter((m) => m.section).map((m) => m.name)).toEqual(['Verse', 'Intro', 'Chorus'])
    expect(r.store.project.lanes[0].clips.find((c) => c.id === 'A')!.timelineStart).toBe(8)
    await w.findAll('[data-testid="arrange-delete"]')[2].trigger('click')
    expect(starts(r)).toEqual([0, 8])
  })

  it('says so when there are no sections', () => {
    const r = seed([mk()])
    expect(mountP(r).find('[data-testid="arrange-empty"]').exists()).toBe(true)
  })
})

describe('WarpEditorPanel focus', () => {
  it('gives the focus back to the clip when it closes and the opener is gone', async () => {
    const r = seed([mk()])
    const clipEl = document.createElement('div'); clipEl.setAttribute('data-clip-id', 'c1'); clipEl.tabIndex = 0; document.body.appendChild(clipEl)
    const w = mount(WarpEditorPanel, { props: { clip: r.store.project.lanes[0].clips[0], bpm: 120, source: clickBuffer([0.5], 4) }, global: { plugins: [i18n('en'), r.pinia] }, attachTo: document.body })
    w.unmount()
    expect(document.activeElement).toBe(clipEl)
    clipEl.remove()
  })
})
