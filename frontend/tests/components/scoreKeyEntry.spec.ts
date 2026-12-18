// STU-039: note entry from the keyboard in the score editor (useScoreEditor.onKey): arrows pick the pitch, Enter writes it at
// the cursor, R a rest, Shift+letter jumps to a note letter, "?" toggles the shortcut sheet; the arrows still move a selection.
import { describe, expect, it } from 'vitest'
import { createScoreEditor } from '../../src/components/score/useScoreEditor'

function make() {
  let abc = ''
  const ed = createScoreEditor({ getAbc: () => abc, setAbc: (a) => { abc = a }, lyrics: () => '', style: () => '' })
  return ed
}
function key(ed: ReturnType<typeof make>, k: string, o: KeyboardEventInit & { target?: HTMLElement } = {}): { handled: boolean; prevented: boolean } {
  const e = new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...o })
  if (o.target) Object.defineProperty(e, 'target', { value: o.target })
  const handled = ed.onKey(e)
  return { handled, prevented: e.defaultPrevented }
}
const notes = (ed: ReturnType<typeof make>) => ed.score.value.voices[ed.ui.activeVoice]

describe('keyboard note entry', () => {
  it('Up/Down with no selection change the entry pitch, Shift = octave, and announce it', () => {
    const ed = make()
    expect(ed.ui.entryPitch).toBe(60)
    expect(key(ed, 'ArrowUp').handled).toBe(true)
    expect(ed.ui.entryPitch).toBe(61)
    key(ed, 'ArrowDown'); key(ed, 'ArrowDown')
    expect(ed.ui.entryPitch).toBe(59)
    key(ed, 'ArrowUp', { shiftKey: true })
    expect(ed.ui.entryPitch).toBe(71)
    expect(ed.ui.entryOn).toBe(true)
    expect(ed.ui.entryMsg.length).toBeGreaterThan(0)
  })
  it('Enter writes the entry pitch at the cursor and moves the cursor on by the chosen length', () => {
    const ed = make()
    const dur = ed.ui.dur
    expect(key(ed, 'Enter').prevented).toBe(true)
    expect(notes(ed).length).toBe(1)
    expect(notes(ed)[0].pitch).toBe(60)
    expect(notes(ed)[0].start).toBe(0)
    expect(ed.ui.cursorTick).toBe(dur)
    key(ed, 'ArrowUp'); key(ed, 'ArrowUp'); key(ed, 'Enter')
    expect(notes(ed).map((n) => [n.pitch, n.start])).toEqual([[60, 0], [62, dur]])
    expect(ed.ui.cursorTick).toBe(2 * dur)
  })
  it('the number keys set the length of the next entered note', () => {
    const ed = make()
    key(ed, '4'); const d = ed.ui.dur
    key(ed, 'Enter')
    expect(notes(ed)[0].dur).toBe(d)
    expect(ed.ui.cursorTick).toBe(d)
  })
  it('Shift+letter jumps to the nearest natural of that letter; Enter writes it', () => {
    const ed = make()
    key(ed, 'E', { shiftKey: true })
    expect(ed.ui.entryPitch).toBe(64)
    key(ed, 'A', { shiftKey: true })
    expect(ed.ui.entryPitch).toBe(69)
    key(ed, 'Enter')
    expect(notes(ed)[0].pitch).toBe(69)
  })
  it('R writes a rest: the cursor moves, no note is added', () => {
    const ed = make()
    const before = ed.ui.cursorTick
    expect(key(ed, 'r').handled).toBe(true)
    expect(ed.ui.cursorTick).toBeGreaterThan(before)
    expect(notes(ed).length).toBe(0)
  })
  it('? opens and closes the shortcut sheet', () => {
    const ed = make()
    key(ed, '?', { shiftKey: true }); expect(ed.ui.keysOpen).toBe(true)
    key(ed, '?', { shiftKey: true }); expect(ed.ui.keysOpen).toBe(false)
  })
  it('with a selection the arrows still move the selected note (not the entry pitch)', () => {
    const ed = make()
    key(ed, 'Enter')
    const id = notes(ed)[0].id
    ed.select([id])
    const p0 = notes(ed)[0].pitch
    key(ed, 'ArrowUp')
    expect(notes(ed)[0].pitch).not.toBe(p0)
    expect(ed.ui.entryPitch).toBe(60)
  })
  it('Enter and the arrows on a focused button are left to the button, typing in a field is never taken', () => {
    const ed = make()
    const btn = document.createElement('button'); document.body.appendChild(btn)
    expect(key(ed, 'Enter', { target: btn }).handled).toBe(false)
    expect(notes(ed).length).toBe(0)
    const input = document.createElement('input'); document.body.appendChild(input)
    expect(key(ed, 'r', { target: input }).handled).toBe(false)
    expect(key(ed, 'Enter', { target: input }).handled).toBe(false)
  })
  it('a view-only editor writes nothing', () => {
    const ed = createScoreEditor({ getAbc: () => '', setAbc: () => undefined, lyrics: () => '', style: () => '', readOnly: true })
    expect(key(ed as ReturnType<typeof make>, 'Enter').handled).toBe(false)
    expect(ed.score.value.voices[ed.ui.activeVoice].length).toBe(0)
  })
})

import { nextTick } from 'vue'
import ScoreEditor from '../../src/components/score/ScoreEditor.vue'
import { mountWith } from './helpers'

describe('keyboard note entry in the mounted ScoreEditor', () => {
  it('Enter writes a note, the status row shows the entry pitch chip and reads it out, ? opens the sheet with the new keys', async () => {
    ;(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} }
    const ed = make()
    ed.ui.view = 'roll'
    // a first note so the piano roll (and its status row) shows
    key(ed, 'Enter')
    const w = mountWith(ScoreEditor, { editor: ed })
    await nextTick()
    const root = w.find('[tabindex], .se-root, section, div')
    const target = w.find('.se-root').element as HTMLElement
    const fire = async (k: string, o: KeyboardEventInit = {}) => { target.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...o })); await nextTick() }
    expect(root).toBeTruthy()
    await fire('ArrowUp')
    await fire('ArrowUp')
    await fire('Enter')
    expect(ed.score.value.voices[ed.ui.activeVoice].map((n) => n.pitch)).toEqual([60, 62])
    expect(ed.ui.entryMsg).toMatch(/written/)
    const live = w.find('[data-testid="entry-live"]')
    expect(live.exists()).toBe(true)
    expect(live.attributes('aria-live')).toBe('polite')
    expect(live.text()).toMatch(/written/)
    expect(w.find('[data-testid="entry-chip"]').text()).toMatch(/Entry: /)
    await fire('?', { shiftKey: true })
    expect(ed.ui.keysOpen).toBe(true)
    await nextTick()
    expect(document.body.textContent).toContain('Write a note at the cursor')
  })
})
