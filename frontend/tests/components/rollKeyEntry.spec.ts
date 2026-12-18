// STU-039: keyboard note entry in the piano roll (the Editor's RollPanel and the Sampler share it) and its tool keys.
import { describe, expect, it, vi } from 'vitest'
import { mountWith } from './helpers'
import PianoRoll from '../../src/components/sampler/PianoRoll.vue'
import type { NoteEvent } from '../../src/audio/samplerProject'

vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
const base = { notes: [] as NoteEvent[], ticksPerBar: 96, ticksPerBeat: 24, totalTicks: 192, step: 6, zoom: 48, register: 60 }
const key = async (w: ReturnType<typeof mountWith>, k: string, extra: Record<string, unknown> = {}) => {
  const root = w.find('[role=application]')
  await root.trigger('keydown', { key: k, code: k, ...extra })
}
const lastEdit = (w: ReturnType<typeof mountWith>) => { const e = w.emitted('edit'); return e ? (e[e.length - 1][0] as NoteEvent[]) : null }

describe('PianoRoll keyboard note entry', () => {
  it('Enter writes a note of one grid step at the entry cursor and the cursor moves on', async () => {
    const w = mountWith(PianoRoll, base)
    await key(w, 'Enter')
    let n = lastEdit(w)!
    expect(n).toHaveLength(1)
    expect(n[0]).toMatchObject({ pitch: 60, start: 0, dur: 6, vel: 100 })
    expect(w.emitted('commit')).toHaveLength(1)
    await w.setProps({ notes: n })
    await key(w, 'Enter')
    n = lastEdit(w)!
    expect(n.map((x) => x.start).sort((a, b) => a - b)).toEqual([0, 6])
  })
  it('arrows move the entry cursor when no note is selected; Shift moves a bar or an octave', async () => {
    const w = mountWith(PianoRoll, base)
    await key(w, 'ArrowUp'); await key(w, 'ArrowUp', { shiftKey: true }); await key(w, 'ArrowRight'); await key(w, 'ArrowRight', { shiftKey: true })
    await key(w, 'Enter')
    expect(lastEdit(w)![0]).toMatchObject({ pitch: 60 + 1 + 12, start: 6 + 96 })
    expect(w.emitted('audition')!.length).toBeGreaterThanOrEqual(2)
  })
  it('the cursor stays inside the clip and announces itself', async () => {
    const w = mountWith(PianoRoll, base)
    await key(w, 'ArrowLeft')
    await key(w, 'Enter')
    expect(lastEdit(w)![0].start).toBe(0)
    for (let i = 0; i < 6; i++) await key(w, 'ArrowRight', { shiftKey: true })
    await key(w, 'Enter')
    const starts = lastEdit(w)!.map((x) => x.start)
    expect(Math.max(...starts)).toBeLessThan(192)
    expect(w.find('[data-testid=roll-entry-status]').text()).toMatch(/bar \d+, beat \d/)
  })
  it('with notes selected the arrows still move them, not the cursor', async () => {
    const notes: NoteEvent[] = [{ id: 'a', pitch: 64, start: 0, dur: 6, vel: 100 }]
    const w = mountWith(PianoRoll, { ...base, notes })
    const root = w.find('[role=application]')
    await root.trigger('keydown', { key: 'a', code: 'KeyA', ctrlKey: true })
    await key(w, 'ArrowUp')
    expect(lastEdit(w)![0].pitch).toBe(65)
  })
  it('a key press that did not start on the roll itself is ignored', async () => {
    const w = mountWith(PianoRoll, base)
    await w.find('canvas').trigger('keydown', { key: 'Enter', code: 'Enter' })
    expect(w.emitted('edit')).toBeUndefined()
  })
})
