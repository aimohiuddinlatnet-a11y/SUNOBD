// STU-009: audio clip loop markers in the editor store (the store loads under vite, not under node --test).
import { describe, expect, it } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { useEditorStore } from '../../src/stores/editor'

describe('audio clip loop (STU-009)', () => {
  it('setClipLoop keeps the window as loop markers; off returns to one pass; markers clamp and refuse tiny ranges', () => {
    setActivePinia(createPinia())
    const s = useEditorStore()
    s.project.lanes = [{ id: 'l1', name: 'a', clips: [{ id: 'c1', sourceLabel: 'x', timelineStart: 0, trimStart: 0.5, trimEnd: 2 }], settings: s.project.master as never }]
    s.setClipLoop('c1', true)
    let c = s.project.lanes[0].clips[0]
    expect([c.loop, c.loopStart, c.loopEnd]).toEqual([true, 0.5, 2])
    s.updateClip('c1', { trimEnd: 7 })
    s.setClipLoopMarkers('c1', 1, 1.5, 2)
    c = s.project.lanes[0].clips[0]
    expect([c.loop, c.loopStart, c.loopEnd, c.trimEnd]).toEqual([true, 1, 1.5, 7])
    s.setClipLoopMarkers('c1', 1, 1.005, 2)
    expect(s.project.lanes[0].clips[0].loopEnd).toBe(1.5)
    s.setClipLoop('c1', false)
    c = s.project.lanes[0].clips[0]
    expect([c.loop, c.trimEnd]).toEqual([false, 1.5])
  })
})
