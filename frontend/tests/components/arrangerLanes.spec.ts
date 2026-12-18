// STU-031: the audio the AI arranger receives is built only from the lanes the user chose (renderContext). Real project
// model and real mixing code; the "audio" is two synthetic tones standing in for two lanes (this checks routing, not AI).
import { describe, expect, it, vi } from 'vitest'

vi.mock('../../src/composables/audioPlayback', () => ({ getSharedAudioCtx: () => ({ sampleRate: 8000 }) }))

class FakeBuffer {
  numberOfChannels: number; length: number; sampleRate: number; duration: number; private ch: Float32Array[]
  constructor(o: { numberOfChannels: number; length: number; sampleRate: number }) {
    this.numberOfChannels = o.numberOfChannels; this.length = o.length; this.sampleRate = o.sampleRate; this.duration = o.length / o.sampleRate
    this.ch = Array.from({ length: o.numberOfChannels }, () => new Float32Array(o.length))
  }
  getChannelData(i: number) { return this.ch[i] }
}
vi.stubGlobal('AudioBuffer', FakeBuffer)

import { renderContext } from '../../src/utils/aiParts'
import { defaultChannelSettings } from '../../src/audio/mixerEngine'
import type { Clip, TimelineLane, TimelineProject } from '../../src/audio/timelineTypes'

const SR = 8000
const tone = (hz: number, seconds: number): AudioBuffer => {
  const b = new FakeBuffer({ numberOfChannels: 1, length: SR * seconds, sampleRate: SR })
  const d = b.getChannelData(0)
  for (let i = 0; i < d.length; i++) d[i] = 0.5 * Math.sin((2 * Math.PI * hz * i) / SR)
  return b as unknown as AudioBuffer
}
const lane = (id: string, url: string): TimelineLane => ({
  id, name: id, settings: defaultChannelSettings(),
  clips: [{ id: `c-${id}`, sourceUrl: url, sourceLabel: id, timelineStart: 0, trimStart: 0, trimEnd: 4, originalBpm: 120 } as Clip],
}) as unknown as TimelineLane
const project = { version: 1, lanes: [lane('drums', 'u-a'), lane('bass', 'u-b'), lane('vox', 'u-c')], bpm: 120, pxPerSecond: 40, snapEnabled: false } as unknown as TimelineProject
const buffers = new Map<string, AudioBuffer>([['u-a', tone(440, 4)], ['u-b', tone(1000, 4)], ['u-c', tone(2000, 4)]])

/** Energy of the rendered mono signal at one frequency (single-bin DFT), as a fraction of its total energy. */
function share(buf: AudioBuffer, hz: number): number {
  const d = buf.getChannelData(0)
  let re = 0, im = 0, tot = 0
  for (let i = 0; i < d.length; i++) { re += d[i] * Math.cos((2 * Math.PI * hz * i) / SR); im += d[i] * Math.sin((2 * Math.PI * hz * i) / SR); tot += d[i] * d[i] }
  return ((re * re + im * im) * 2 / d.length) / Math.max(tot, 1e-12)
}

describe('arranger context lanes', () => {
  it('only the chosen lanes reach the audio sent to the arranger', () => {
    const { buffer } = renderContext(project, buffers, ['drums', 'vox'], 0, 3)
    expect(share(buffer, 440)).toBeGreaterThan(0.4)
    expect(share(buffer, 2000)).toBeGreaterThan(0.4)
    expect(share(buffer, 1000)).toBeLessThan(0.001) // the bass lane was not chosen: none of it is in the request audio
  })
  it('a single chosen lane is the whole context; no lane gives silence', () => {
    const one = renderContext(project, buffers, ['bass'], 0, 3).buffer
    expect(share(one, 1000)).toBeGreaterThan(0.95)
    expect(share(one, 440)).toBeLessThan(0.001)
    const none = renderContext(project, buffers, [], 0, 3).buffer
    expect(Math.max(...Array.from(none.getChannelData(0)).map(Math.abs))).toBe(0)
  })
  it('a muted clip of a chosen lane is left out', () => {
    const p = { ...project, lanes: project.lanes.map((l) => (l.id === 'drums' ? { ...l, clips: l.clips.map((c) => ({ ...c, muted: true })) } : l)) } as TimelineProject
    const { buffer } = renderContext(p, buffers, ['drums', 'bass'], 0, 3)
    expect(share(buffer, 440)).toBeLessThan(0.001)
    expect(share(buffer, 1000)).toBeGreaterThan(0.95)
  })
})
