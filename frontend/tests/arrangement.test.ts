// Arrangement sections: duplicate / move / delete with ripple; clips cut at the edges, nothing lost or overlapped.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { arrangementEnd, deleteSection, duplicateSection, moveSection, sectionsOf } from '../src/audio/arrangement.ts'
import type { ArrangementState } from '../src/audio/arrangement.ts'
import type { Clip } from '../src/audio/timelineTypes.ts'

let n = 0
const id = (): string => `id${++n}`
const clip = (cid: string, start: number, len: number, extra: Partial<Clip> = {}): Clip => ({ id: cid, sourceUrl: 'u', sourceLabel: cid, timelineStart: start, trimStart: 0, trimEnd: len, ...extra })
const base = (): ArrangementState => ({
  lanes: [{ id: 'L1', name: 'a', settings: {} as never, clips: [clip('A', 0, 8), clip('B', 8, 8), clip('C', 16, 8)] },
          { id: 'L2', name: 'b', settings: {} as never, clips: [clip('long', 2, 20, { trimStart: 1, trimEnd: 21 })] }],
  markers: [{ id: 'm1', t: 0, name: 'Intro', section: true }, { id: 'm2', t: 8, name: 'Verse', section: true }, { id: 'm3', t: 16, name: 'Chorus', section: true }, { id: 'loc', t: 10, name: 'Hit' }],
})
const flat = (st: ArrangementState): { lane: string; start: number; end: number; trim: number }[] =>
  st.lanes.flatMap((l) => l.clips.map((c) => ({ lane: l.id, start: c.timelineStart, end: c.timelineStart + c.trimEnd - c.trimStart, trim: c.trimStart }))).sort((a, b) => a.lane.localeCompare(b.lane) || a.start - b.start)

test('sectionsOf uses only section markers; last ends at the total', () => {
  const s = sectionsOf(base().markers, 24)
  assert.deepEqual(s.map((x) => [x.name, x.start, x.end]), [['Intro', 0, 8], ['Verse', 8, 16], ['Chorus', 16, 24]])
})

test('duplicateSection: Verse copied after itself, later material rippled, long clip cut and covered', () => {
  const r = duplicateSection(base(), 'm2', 120, id)!
  const lane1 = flat(r.state).filter((c) => c.lane === 'L1')
  assert.deepEqual(lane1.map((c) => [c.start, c.end]), [[0, 8], [8, 16], [16, 24], [24, 32]])
  const total = flat(r.state).filter((c) => c.lane === 'L2')
  // source coverage: the long clip's audio 1..21 is still all there and the verse part (src 7..15) appears twice
  const covered = total.reduce((a, c) => a + (c.end - c.start), 0)
  assert.equal(covered, 20 + 8)
  assert.deepEqual(r.state.markers.filter((m) => m.section).map((m) => [m.name, m.t]), [['Intro', 0], ['Verse', 8], ['Verse 2', 16], ['Chorus', 24]])
  assert.equal(r.state.markers.find((m) => m.id === r.newSectionId)!.t, 16)
  assert.equal(r.state.markers.find((m) => m.id === 'loc')!.t, 10) // locator inside the section stays; its copy exists at 18
  assert.ok(r.state.markers.some((m) => m.name === 'Hit' && m.t === 18))
  // original untouched
  assert.equal(base().lanes[0].clips.length, 3)
})

test('moveSection: Chorus to the front keeps lengths and total; clips follow their sections', () => {
  const st = base()
  const before = arrangementEnd(st, 120)
  const r = moveSection(st, 'm3', 0, 120, id)!
  assert.equal(arrangementEnd(r, 120), before)
  assert.deepEqual(r.markers.filter((m) => m.section).map((m) => [m.name, m.t]), [['Chorus', 0], ['Intro', 8], ['Verse', 16]])
  const l1 = flat(r).filter((c) => c.lane === 'L1')
  assert.deepEqual(l1.map((c) => [c.start, c.end]), [[0, 8], [8, 16], [16, 24]])
  assert.equal(r.lanes[0].clips.find((c) => c.id === 'C')!.timelineStart, 0)
  assert.equal(r.lanes[0].clips.find((c) => c.id === 'A')!.timelineStart, 8)
  // the long clip's piece from the Chorus range (src offset 15) now starts at 0
  const piece = r.lanes[1].clips.find((c) => c.timelineStart === 0)!
  assert.equal(piece.trimStart, 15)
  // no overlap within a lane
  for (const l of r.lanes) { const s = [...l.clips].sort((a, b) => a.timelineStart - b.timelineStart); for (let i = 1; i < s.length; i++) assert.ok(s[i].timelineStart >= s[i - 1].timelineStart + s[i - 1].trimEnd - s[i - 1].trimStart - 1e-9) }
})

test('moveSection to the same place and unknown id', () => {
  assert.deepEqual(flat(moveSection(base(), 'm2', 1, 120, id)!), flat(base()))
  assert.equal(moveSection(base(), 'nope', 0, 120, id), null)
})

test('deleteSection with ripple closes the gap; without keeps later clips in place', () => {
  const r = deleteSection(base(), 'm2', 120, id)!
  assert.deepEqual(flat(r).filter((c) => c.lane === 'L1').map((c) => [c.start, c.end]), [[0, 8], [8, 16]])
  assert.deepEqual(r.markers.filter((m) => m.section).map((m) => [m.name, m.t]), [['Intro', 0], ['Chorus', 8]])
  assert.ok(!r.markers.some((m) => m.name === 'Hit'))
  const k = deleteSection(base(), 'm2', 120, id, false)!
  assert.deepEqual(flat(k).filter((c) => c.lane === 'L1').map((c) => c.start), [0, 16])
})

test('note clips are cut with their notes', () => {
  const st = base()
  st.lanes[0].clips = [{ id: 'N', type: 'midi', sourceLabel: 'n', timelineStart: 0, trimStart: 0, trimEnd: 16, notes: [{ id: 'a', pitch: 60, startSec: 1, durationSec: 1, velocity: 90 }, { id: 'b', pitch: 62, startSec: 9, durationSec: 1, velocity: 90 }] } as Clip]
  const r = duplicateSection(st, 'm2', 120, id)!
  const notes = r.state.lanes[0].clips.flatMap((c) => (c.notes ?? []).map((x) => c.timelineStart - c.trimStart + x.startSec))
  assert.deepEqual(notes.sort((a, b) => a - b), [1, 9, 17])
})

test('automation points follow their section (duplicate copies, delete drops + ripples, move shifts)', () => {
  const st = base()
  st.lanes[0].automation = [{ param: 'volume', points: [{ t: 1, v: 0.1 }, { t: 9, v: 0.9 }, { t: 17, v: 0.5 }] } as never]
  const pts = (s: ArrangementState): number[] => (s.lanes[0].automation![0].points).map((p) => p.t)
  assert.deepEqual(pts(duplicateSection(st, 'm2', 120, id)!.state), [1, 9, 17, 25])
  assert.deepEqual(pts(deleteSection(st, 'm2', 120, id)!), [1, 9])
  assert.deepEqual(moveSection(st, 'm3', 0, 120, id)!.lanes[0].automation![0].points.map((p) => [p.t, p.v]), [[1, 0.5], [9, 0.1], [17, 0.9]])
})
