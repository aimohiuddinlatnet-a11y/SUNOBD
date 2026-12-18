// Batch U edit package: meter grid / clicks (DAW-004), range + clip render helpers (STU-037), pitch bend / mod wheel curve (STU-017),
// pitch + formant fields reach the processed buffer (DAW-010, STU-007), recorded MIDI channel in the SMF (STU-018).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { barBeat, barSeconds, clickTimes, meterBeatSec, snapStepSec } from '../src/audio/timelineMath.ts'
import { projectWithOnlyClip, slicePcm } from '../src/audio/exportRange.ts'
import { bendAt, modAt, hasBend, hasMod } from '../src/audio/noteExpression.ts'
import { processedKey, needsProcessing } from '../src/audio/timelineTypes.ts'
import { processPcm } from '../src/audio/clipProcessing.ts'
import { noteTracks, projectToMidi, readMidi } from '../src/utils/midiExport.ts'
import type { TimelineProject } from '../src/audio/timelineTypes.ts'

test('meter: 3/4 and 6/8 bars, beats, clicks and snap steps follow the tempo (quarter notes)', () => {
  assert.equal(meterBeatSec(120, { unit: 8 }), 0.25)
  assert.equal(barSeconds(120, { beats: 3, unit: 4 }), 1.5)
  assert.equal(barSeconds(120, { beats: 6, unit: 8 }), 1.5)
  assert.equal(barSeconds(120), 2)
  const c = clickTimes(0, 3, 120, 6, 4000, 8)
  assert.equal(c.length, 12)
  assert.deepEqual(c.filter((x) => x.accent).map((x) => x.sec), [0, 1.5])
  assert.equal(clickTimes(0, 2, 120, 3).filter((x) => x.accent).length, 2) // 3/4: bar lines at 0 and 1.5
  assert.equal(snapStepSec({ resolution: 'bar', rulerMode: 'bars', pxPerSecond: 40, bpm: 120, meter: { beats: 3, unit: 4 } }), 1.5)
  assert.equal(snapStepSec({ resolution: 'beat', rulerMode: 'bars', pxPerSecond: 40, bpm: 120, meter: { beats: 6, unit: 8 } }), 0.25)
  assert.equal(barBeat(1.25, 120, { beats: 6, unit: 8 }), '1.6')
  assert.equal(barBeat(1.5, 120, { beats: 3, unit: 4 }), '2.1')
  assert.equal(barBeat(1.5, 120), '1.4')
})

test('range and clip render helpers', () => {
  const ch = [Float32Array.from({ length: 100 }, (_, i) => i)]
  const s = slicePcm(ch, 10, 2, 5)
  assert.equal(s[0].length, 30); assert.equal(s[0][0], 20); assert.equal(s[0][29], 49)
  assert.equal(slicePcm(ch, 10, 9, 99)[0].length, 10) // clamped to the buffer
  const clip = (id: string) => ({ id, sourceLabel: id, timelineStart: 0, trimStart: 0, trimEnd: 1 })
  const p = { version: 1, lanes: [{ id: 'l1', name: 'a', clips: [clip('c1'), clip('c2')], settings: { solo: true, muted: false, volume: 1 } }, { id: 'l2', name: 'b', clips: [clip('c3')], settings: { solo: false, muted: false, volume: 1 } }], bpm: 120 } as unknown as TimelineProject
  const only = projectWithOnlyClip(p, 'c3')!
  assert.deepEqual(only.project.lanes.map((l) => l.clips.map((c) => c.id)), [[], ['c3']])
  assert.ok(only.project.lanes.every((l) => !l.settings.solo)) // another lane's solo does not silence the clip
  assert.equal(projectWithOnlyClip(p, 'nope'), null)
})

test('pitch bend and mod wheel curves are step-wise from the clip start', () => {
  const ctrl = [{ kind: 'bend' as const, value: 1, t: 1 }, { kind: 'bend' as const, value: 0, t: 2 }, { kind: 'cc' as const, cc: 1, value: 127, t: 3 }, { kind: 'cc' as const, cc: 64, value: 127, t: 3.5 }]
  assert.equal(bendAt(ctrl, 0.5), 0); assert.equal(bendAt(ctrl, 1.5), 1); assert.equal(bendAt(ctrl, 2.5), 0)
  assert.equal(modAt(ctrl, 2.9), 0); assert.equal(modAt(ctrl, 3.1), 1)
  assert.ok(hasBend(ctrl) && hasMod(ctrl) && !hasBend([]) && !hasMod([{ kind: 'cc', cc: 64, value: 1, t: 0 }]))
})

test('pitch / formant fields make the clip need a processed buffer with its own key', () => {
  const base = { sourceUrl: 'u', type: 'audio' as const }
  assert.equal(needsProcessing(base), false)
  assert.equal(needsProcessing({ ...base, pitchSemitones: 2 }), true)
  assert.equal(needsProcessing({ ...base, formantSemitones: -3 }), true)
  const a = processedKey({ ...base, pitchSemitones: 2 }, 120), b = processedKey({ ...base, pitchSemitones: 3 }, 120), c = processedKey({ ...base, pitchSemitones: 2, formantSemitones: 1 }, 120)
  assert.ok(a && b && c && new Set([a, b, c]).size === 3)
  const x = new Float32Array(44100).map((_, i) => Math.sin((2 * Math.PI * 440 * i) / 44100) * 0.5)
  const y = processPcm([x], 44100, { dstSeconds: 1, pitchSemitones: 12 })[0]
  assert.equal(y.length, x.length) // the duration is kept
  let z = 0; for (let i = 4000; i < 30000; i++) if (y[i - 1] < 0 && y[i] >= 0) z++
  assert.ok(Math.abs(z / (26000 / 44100) - 880) < 25, `zero crossings -> ${z / (26000 / 44100)} Hz`)
})

test('a clip recorded on MIDI channel 3 keeps it in the SMF; other lanes get the next free channels', () => {
  const clip = (ch: number) => ({ id: 'c' + ch, type: 'midi' as const, sourceLabel: 'n', timelineStart: 0, trimStart: 0, trimEnd: 2, notes: [{ id: 'n', note: 60, startSec: 0, durationSec: 1, velocity: 0.8, channel: ch }] })
  const lane = (id: string, ch: number) => ({ id, name: id, kind: 'instrument' as const, clips: [clip(ch)], settings: { volume: 1, muted: false, solo: false } })
  const p = { version: 1, lanes: [lane('a', 0), lane('b', 2)], bpm: 120, snapEnabled: false, pxPerSecond: 40, master: {} } as unknown as TimelineProject
  assert.deepEqual(noteTracks(p).map((t) => t.channel), [0, 2])
  const p2 = { ...p, lanes: [lane('a', 2), lane('b', 2)] } as TimelineProject
  assert.deepEqual(noteTracks(p2).map((t) => t.channel), [2, 0]) // taken: the second lane gets the next free one
  const m = readMidi(projectToMidi(p, 'x'))
  assert.ok(m.tracks.some((t) => t.notes.some((n) => n.channel === 2)))
})
