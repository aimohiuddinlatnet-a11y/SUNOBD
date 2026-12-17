// B-D2 / A-D02: the Editor's notes exported as a Standard MIDI File and DAWproject note data.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { dawprojectNotes, noteTracks, projectToMidi, readMidi } from '../src/utils/midiExport.ts'
import type { Clip, TimelineLane, TimelineProject } from '../src/audio/timelineTypes.ts'

const settings = (over: Record<string, unknown> = {}) => ({ volume: 1, pan: 0, muted: false, solo: false, ...over }) as unknown as TimelineLane['settings']
const nClip = (id: string, start: number, notes: [number, number, number, number][], over: Partial<Clip> = {}): Clip => ({
  id, type: 'midi', sourceLabel: id, timelineStart: start, trimStart: 0, trimEnd: 4, bars: 2, originalBpm: 120, warpEnabled: true,
  notes: notes.map(([note, startSec, durationSec, velocity]) => ({ note, startSec, durationSec, velocity, channel: 0 })), ...over,
})
function project(bpm = 120): TimelineProject {
  return {
    version: 1, bpm, pxPerSecond: 50, snapEnabled: false, master: {} as TimelineProject['master'],
    lanes: [
      { id: 'a', name: 'Audio lane', clips: [{ id: 'x', type: 'audio', sourceUrl: '/a.wav', sourceLabel: 'x', timelineStart: 0, trimStart: 0, trimEnd: 2 }], settings: settings() },
      { id: 'b', name: 'Analog bass', kind: 'instrument', clips: [nClip('c1', 0, [[36, 0, 0.5, 1], [43, 1, 0.5, 0.5]]), nClip('c2', 4, [[38, 0, 1, 0.8]])], settings: settings() },
      { id: 'd', name: 'Kit', kind: 'drums', clips: [nClip('c3', 0, [[36, 0, 0.25, 1], [38, 0.5, 0.25, 0.9]])], settings: settings() },
      { id: 'e', name: 'Muted lane', kind: 'instrument', clips: [nClip('c4', 0, [[60, 0, 1, 1]])], settings: settings({ muted: true }) },
      { id: 'f', name: 'Second synth', kind: 'instrument', clips: [nClip('c5', 2, [[72, 0, 1, 1]], { muted: false })], settings: settings() },
    ],
  }
}

test('noteTracks: only audible note lanes, instruments on channels 1.. (never 10), drums on 10', () => {
  const t = noteTracks(project())
  assert.deepEqual(t.map((x) => [x.name, x.channel, x.drums, x.notes.length]), [['Analog bass', 0, false, 3], ['Kit', 9, true, 2], ['Second synth', 1, false, 1]])
})

test('SMF round trip at 120 BPM: format 1, 480 PPQ, tempo, note ticks, velocities and channels exact', () => {
  const bytes = projectToMidi(project(), 'Song')!
  assert.ok(bytes)
  const m = readMidi(bytes)
  assert.equal(m.format, 1)
  assert.equal(m.ppq, 480)
  assert.equal(m.tempoBpm, 120)
  assert.deepEqual(m.tracks.map((t) => t.name), ['Song', 'Analog bass', 'Kit', 'Second synth'])
  const bass = m.tracks[1].notes.sort((a, b) => a.tick - b.tick)
  // 1 s = 2 beats = 960 ticks; the second clip starts at 4 s = 3840 ticks
  assert.deepEqual(bass.map((n) => [n.tick, n.dur, n.key, n.vel, n.channel]), [[0, 480, 36, 127, 0], [960, 480, 43, 64, 0], [3840, 960, 38, 102, 0]])
  assert.deepEqual(m.tracks[2].notes.map((n) => [n.tick, n.key, n.channel]), [[0, 36, 9], [480, 38, 9]])
  assert.deepEqual(m.tracks[3].notes.map((n) => [n.tick, n.key, n.channel]), [[1920, 72, 1]])
})

test('tempo scales the ticks: at 90 BPM a warped note clip keeps its beat positions', () => {
  const p = project(90)
  const tr = noteTracks(p)[0]
  // the clip is warped from 120 to 90 BPM: source second 1 plays at 1 x 120/90 = 1.3333 s = 2 beats at 90 BPM (same beats as at 120)
  assert.ok(Math.abs(tr.notes[1].startBeat - 2) < 1e-9, `${tr.notes[1].startBeat}`)
  const m = readMidi(projectToMidi(p)!)
  assert.equal(m.tempoBpm, 90)
  assert.equal(m.tracks[1].notes.sort((a, b) => a.tick - b.tick)[1].tick, 960)
})

test('controllers recorded with a clip (bend, mod wheel, sustain) are written as events', () => {
  const p = project()
  p.lanes[1].clips[0].controllers = [{ kind: 'bend', value: 1, t: 0.5 }, { kind: 'bend', value: -1, t: 0.75 }, { kind: 'cc', cc: 1, value: 90, t: 0.5 }, { kind: 'cc', cc: 64, value: 127, t: 0.1 }]
  const m = readMidi(projectToMidi(p)!)
  assert.deepEqual(m.tracks[1].bends, [16383, 0])
  assert.deepEqual(m.tracks[1].ccs.sort((a, b) => a[0] - b[0]), [[1, 90], [64, 127]])
})

test('no notes -> no MIDI file; solo and clip mute are respected; loops are unrolled', () => {
  const p = project()
  for (const l of p.lanes) if (l.kind) l.clips = []
  assert.equal(projectToMidi(p), null)
  const q = project()
  q.lanes[2].settings = settings({ solo: true })
  assert.deepEqual(noteTracks(q).map((t) => t.name), ['Kit'])
  const r = project()
  r.lanes[1].clips[1].muted = true
  assert.equal(noteTracks(r)[0].notes.length, 2)
  const loop = project()
  loop.lanes[1].clips = [nClip('lp', 0, [[40, 0, 0.5, 1]], { loop: true, bars: 1, trimEnd: 6 })]
  assert.equal(noteTracks(loop)[0].notes.length, 3) // a 2 s bar repeated over 6 s
})

test('DAWproject notes: one notes track per lane with <Note> elements in beats, valid ids and names escaped', () => {
  let n = 100
  const tracks = noteTracks(project())
  tracks[0].name = 'Bass & "Lead" <1>'
  const x = dawprojectNotes(tracks, () => `id${n++}`, 'idM', () => '#ff8800')
  const all = [...x.structure, ...x.lanes].join('\n')
  assert.equal((all.match(/<Note /g) ?? []).length, 6)
  assert.equal((all.match(/contentType="notes"/g) ?? []).length, 3)
  assert.ok(all.includes('Bass &amp; &quot;Lead&quot; &lt;1&gt; (notes)'))
  assert.ok(all.includes('<Note time="2.000000" duration="1.000000" channel="0" key="43" vel="0.5039"'))
  const ids = [...all.matchAll(/ id="(id\d+)"/g)].map((m) => m[1])
  assert.equal(new Set(ids).size, ids.length, 'ids unique')
  // every Lanes track= refers to a Track in structure
  for (const m of all.matchAll(/<Lanes track="(id\d+)"/g)) assert.ok(x.structure.join('').includes(`id="${m[1]}"`))
})
