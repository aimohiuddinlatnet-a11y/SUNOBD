// STU-012 multi-select clipboard and STU-011 clip info (pure parts).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { copySelection, nextSelection, planDuplicate, planPaste } from '../src/audio/clipClipboard.ts'
import { clipInfo, trackIdOfUrl } from '../src/audio/clipInfo.ts'
import type { Clip, TimelineLane, TimelineProject } from '../src/audio/timelineTypes.ts'

let n = 0
const id = (): string => `n${++n}`
const clip = (cid: string, start: number, len: number, over: Partial<Clip> = {}): Clip =>
  ({ id: cid, type: 'audio', sourceUrl: '/api/tracks/7/audio', sourceLabel: cid, timelineStart: start, trimStart: 0, trimEnd: len, ...over })
const lane = (lid: string, clips: Clip[], kind?: TimelineLane['kind']): TimelineLane =>
  ({ id: lid, name: lid, clips, kind, settings: {} as TimelineLane['settings'] })
function proj(): TimelineProject {
  return {
    version: 1, bpm: 120, pxPerSecond: 50, snapEnabled: false, master: {} as TimelineProject['master'],
    lanes: [
      lane('L0', [clip('a', 1, 2), clip('b', 4, 1)]),
      lane('L1', [clip('c', 2, 3)]),
      lane('I', [{ ...clip('m', 0, 2, { type: 'midi', notes: [{ note: 60, startSec: 0, durationSec: 1, velocity: 0.8, channel: 0 }], linkId: 'lk' }), sourceUrl: undefined }], 'instrument'),
    ],
  }
}

test('copy keeps relative time and lane offsets; paste at 10 s on lane 1 shifts lanes and drops what has no lane', () => {
  const p = proj()
  const pay = copySelection(p, ['a', 'c'])!
  assert.equal(pay.entries.length, 2)
  assert.equal(pay.spanSec, 4) // 1 -> 5
  const out = planPaste(p, pay, 10, 0, id)
  assert.deepEqual(out.placed.map((x) => [x.laneId, x.clip.timelineStart]), [['L0', 10], ['L1', 11]])
  assert.ok(out.placed.every((x) => x.clip.id.startsWith('n')))
  // pasted one lane lower: 'c' would go to lane index 2 = instrument lane: an audio clip does not fit it
  const low = planPaste(p, pay, 10, 1, id)
  assert.equal(low.skipped, 1)
  assert.deepEqual(low.placed.map((x) => x.laneId), ['L1'])
  // original untouched
  assert.equal(p.lanes[0].clips.length, 2)
})

test('a note clip pastes only onto a lane of its kind and loses its link; cloning is deep', () => {
  const p = proj()
  const pay = copySelection(p, ['m'])!
  const onAudio = planPaste(p, pay, 0, 0, id)
  assert.equal(onAudio.placed.length, 0)
  const onInst = planPaste(p, pay, 3, 2, id)
  assert.equal(onInst.placed.length, 1)
  assert.equal(onInst.placed[0].clip.linkId, undefined)
  assert.equal(onInst.placed[0].clip.timelineStart, 3)
  onInst.placed[0].clip.notes![0].note = 99
  assert.equal(p.lanes[2].clips[0].notes![0].note, 60)
})

test('paste never goes below 0 s and a frozen lane is skipped', () => {
  const p = proj()
  p.lanes[1].frozen = { clips: [], at: 0 }
  const pay = copySelection(p, ['c'])!
  assert.equal(planPaste(p, pay, 5, 1, id).placed.length, 0)
  const pay2 = copySelection(p, ['a', 'b'])!
  assert.ok(planPaste(p, pay2, -3, 0, id).placed.every((x) => x.clip.timelineStart >= 0))
})

test('duplicate of several clips: the group lands after its own end on the same lanes, relative positions kept', () => {
  const p = proj()
  const d = planDuplicate(p, ['a', 'b'], 0, id)
  assert.deepEqual(d.map((x) => [x.laneId, x.clip.timelineStart]), [['L0', 5], ['L0', 8]])
  const g = planDuplicate(p, ['a', 'c'], 0.5, id)
  assert.deepEqual(g.map((x) => x.clip.timelineStart), [5 + 0, 5 + 1].map((v, i) => [5, 6][i]))
  assert.deepEqual(planDuplicate(p, ['zz']), [])
})

test('nextSelection: replace, toggle, add', () => {
  assert.deepEqual(nextSelection(['a'], 'b', 'replace'), ['b'])
  assert.deepEqual(nextSelection(['a'], 'b', 'toggle'), ['a', 'b'])
  assert.deepEqual(nextSelection(['a', 'b'], 'a', 'toggle'), ['b'])
  assert.deepEqual(nextSelection(['a'], 'a', 'add'), ['a'])
  assert.deepEqual(nextSelection(['a'], 'b', 'add'), ['a', 'b'])
})

test('clipInfo: timing, warp, processing flags and the library track id', () => {
  const c = clip('x', 2, 3, { trimStart: 1, trimEnd: 4, warpEnabled: true, originalBpm: 100, reversed: true, warpMarkers: [{ src: 1, dst: 1.1 }], fadeInDuration: 0.2 })
  const i = clipInfo(c, 120, 6)
  assert.equal(i.kind, 'audio')
  assert.ok(Math.abs(i.duration - 3 * (100 / 120)) < 1e-12)
  assert.ok(Math.abs(i.end - (2 + 2.5)) < 1e-12)
  assert.deepEqual([i.reversed, i.markers, i.fadeIn, i.trackId, i.sourceSeconds, i.warp.on], [true, 1, 0.2, 7, 6, true])
  assert.equal(trackIdOfUrl('/api/tracks/42/stems/vocals'), 42)
  assert.equal(trackIdOfUrl('blob:xyz'), null)
  const m = clipInfo(proj().lanes[2].clips[0], 120)
  assert.deepEqual([m.kind, m.notes, m.linked, m.trackId], ['midi', 1, true, null])
})
