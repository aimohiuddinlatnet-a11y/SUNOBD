// STU-009: identical copies get the same 32-frame limiter block phase in an export.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { alignCopyPhases, LIMITER_BLOCK_FRAMES } from '../src/audio/copyPhase.ts'
import type { ScheduledClip } from '../src/audio/timelineEngine.ts'

const buf = {} as AudioBuffer
const mk = (t: number, extra: Partial<ScheduledClip> = {}): ScheduledClip => ({ laneIndex: 0, buffer: buf, timelineStart: t, trimStart: 0, trimEnd: 2, ...extra })
const sr = 44100

test('identical copies get one block phase, each moved by at most half a block', () => {
  const clips = [mk(0), mk(4.5), mk(9), mk(13.5)]
  const out = alignCopyPhases(clips, 4410, sr)
  const phase = (c: ScheduledClip) => (Math.round(c.timelineStart * sr) + 4410) % LIMITER_BLOCK_FRAMES
  assert.equal(new Set(out.map(phase)).size, 1)
  out.forEach((c, i) => assert.ok(Math.abs(c.timelineStart - clips[i].timelineStart) * sr <= LIMITER_BLOCK_FRAMES / 2 + 1e-6))
  assert.equal(out[0].timelineStart, 0)
})
test('single clips, other sources and different windows are left alone', () => {
  const other = {} as AudioBuffer
  const clips = [mk(0.001), mk(1.00013, { buffer: other }), mk(2.00007, { trimEnd: 3 })]
  assert.deepEqual(alignCopyPhases(clips, 0, sr), clips)
})
test('the input is not mutated', () => {
  const clips = [mk(0), mk(1.00003)]
  const before = clips[1].timelineStart
  alignCopyPhases(clips, 0, sr)
  assert.equal(clips[1].timelineStart, before)
})
