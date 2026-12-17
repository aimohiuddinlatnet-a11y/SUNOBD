// Score Studio pure helpers: time text, cue operations' preconditions, curve editing, audition sync, error mapping.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  auditionAudioTime, canSplit, curvePoints, cueAt, errorKey, flatCurve, formatUs, mergeNeighbour, needsResync, newCueSpan,
  nudgeCurve, overlapIds, paintCurve, parseTime, pct, xToUs, US,
} from '../src/components/score/studio/studioMath.ts'
import type { Cue, CueSheet } from '../src/api/videoScore.ts'

const cue = (id: string, idx: number, s: number, e: number): Cue => ({
  id, idx, start_us: s * US, end_us: e * US, scene_ids: [], title: id, role: 'ambient', prompt: '', tempo_bpm: null, key: null,
  instruments: [], intensity_start: 0.5, intensity_end: 0.5, vocal: false, lyrics: '', seed: null, locked: false, gen_status: 'none',
  take_id: null, take_ids: [],
})
const sheet = (cues: Cue[]): CueSheet => ({ video_id: 'v', duration_us: 60 * US, fps: '25/1', cues, hit_points: [], target_curve_ref: null, global: {} })

test('formatUs and parseTime round-trip', () => {
  assert.equal(formatUs(0), '0:00.000')
  assert.equal(formatUs(83_456_000), '1:23.456')
  assert.equal(formatUs(3_723_000_000), '1:02:03.000')
  for (const us of [0, 1_500_000, 83_456_000, 3_723_000_000]) assert.equal(parseTime(formatUs(us)), us)
  assert.equal(parseTime('12.5'), 12_500_000)
  assert.equal(parseTime('1:05'), 65_000_000)
  assert.equal(parseTime('abc'), null)
  assert.equal(parseTime(''), null)
  assert.equal(parseTime('1:2:3:4'), null)
  assert.equal(parseTime('-3'), null)
})

test('canSplit keeps both halves at least 250 ms; mergeNeighbour picks the next cue in time', () => {
  const c = cue('a', 0, 0, 10)
  assert.ok(canSplit(c, 5 * US))
  assert.ok(!canSplit(c, 100_000))
  assert.ok(!canSplit(c, 10 * US - 100_000))
  const s = sheet([cue('b', 1, 10, 20), cue('a', 0, 0, 10)])
  assert.equal(mergeNeighbour(s, 'a')?.id, 'b')
  assert.equal(mergeNeighbour(s, 'b'), null)
  assert.equal(mergeNeighbour(s, 'zzz'), null)
})

test('cueAt end is exclusive; newCueSpan appends after the last cue and stops at the video end', () => {
  const s = sheet([cue('a', 0, 0, 10), cue('b', 1, 10, 55)])
  assert.equal(cueAt(s, 10 * US)?.id, 'b')
  assert.equal(cueAt(s, 55 * US), null)
  assert.deepEqual(newCueSpan(s, 60 * US), { start_us: 55 * US, end_us: 60 * US })
  assert.equal(newCueSpan(sheet([cue('a', 0, 0, 60)]), 60 * US), null)
  assert.deepEqual(newCueSpan(sheet([]), 30 * US), { start_us: 0, end_us: 10 * US })
  assert.equal(newCueSpan({ ...sheet([]), duration_us: 0 }, 0), null)
})

test('overlapIds flags both overlapping cues', () => {
  const ids = overlapIds(sheet([cue('a', 0, 0, 10), cue('b', 1, 9, 20), cue('c', 2, 20, 30)]))
  assert.deepEqual([...ids].sort(), ['a', 'b'])
})

test('curve painting is pure, clamped, and blends within the radius', () => {
  const v = flatCurve(10 * US, 10, 0.5)
  assert.equal(v.length, 100)
  const out = paintCurve(v, 10, 5 * US, 1.7, 0)
  assert.equal(out[50], 1)
  assert.equal(v[50], 0.5, 'input unchanged')
  const soft = paintCurve(v, 10, 5 * US, 1, 2)
  assert.ok(soft[50] > soft[49] && soft[49] > soft[48] && soft[48] > 0.5 && soft[47] === 0.5)
  assert.equal(paintCurve(v, 10, 999 * US, 0, 0)[99], 0, 'clamped to the last sample')
  assert.deepEqual(paintCurve([], 10, 0, 1), [])
  assert.equal(nudgeCurve([0.98], 0, 0.05)[0], 1)
  assert.equal(nudgeCurve([0.02], 0, -0.05)[0], 0)
  assert.deepEqual(nudgeCurve([0.5], 3, 0.1), [0.5])
  assert.equal(curvePoints([1, 1, 0, 0], 2).join(), '1,0')
})

test('audition sync maths', () => {
  assert.equal(auditionAudioTime(12.5, 10), 2.5)
  assert.equal(auditionAudioTime(9, 10), 0)
  assert.ok(!needsResync(12.5, 10, 2.45))
  assert.ok(needsResync(12.5, 10, 2.2))
  assert.equal(pct(5 * US, 10 * US), 50)
  assert.equal(pct(5 * US, 0), 0)
  assert.equal(xToUs(150, 100, 100, 10 * US), 5 * US)
  assert.equal(xToUs(0, 100, 100, 10 * US), 0)
})

test('errorKey maps backend codes to specific messages, unknown to generic', () => {
  assert.equal(errorKey('RIGHTS_REQUIRED'), 'rights')
  assert.equal(errorKey('UNSUPPORTED_MEDIA'), 'unsupported')
  assert.equal(errorKey('GPU_BUSY'), 'gpuBusy')
  assert.equal(errorKey('SYNC_UNREACHABLE'), 'syncUnreachable')
  assert.equal(errorKey('NETWORK'), 'unavailable')
  assert.equal(errorKey('SOMETHING_ELSE'), 'generic')
})
