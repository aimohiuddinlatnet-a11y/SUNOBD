// Take lanes and comping (STU-016).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { addTake, compClips, normalizeTakeSet, removeTake, setComp, takeAt } from '../src/audio/takes.ts'
import type { Take } from '../src/audio/takes.ts'

const take = (id: string, start: number, len: number): Take => ({
  id, name: id, clip: { id: 'c-' + id, type: 'audio', sourceUrl: '/api/' + id, sourceLabel: id, timelineStart: start, trimStart: 0, trimEnd: len },
})

test('a new take is heard over its own range, over earlier takes', () => {
  let s = addTake(undefined, take('t1', 2, 4))
  s = addTake(s, take('t2', 2, 4))
  assert.deepEqual(s.comp, [{ start: 2, end: 6, takeId: 't2' }])
  assert.equal(s.takes.length, 2)
  assert.equal(takeAt(s, 3)?.id, 't2')
})

test('comping a stretch from another take splits the comp and joins equal neighbours', () => {
  let s = addTake(undefined, take('t1', 0, 8))
  s = addTake(s, take('t2', 0, 8))
  s = setComp(s, 2, 4, 't1')
  assert.deepEqual(s.comp, [{ start: 0, end: 2, takeId: 't2' }, { start: 2, end: 4, takeId: 't1' }, { start: 4, end: 8, takeId: 't2' }])
  s = setComp(s, 2, 4, 't2')
  assert.deepEqual(s.comp, [{ start: 0, end: 8, takeId: 't2' }])
  // silence a stretch
  s = setComp(s, 3, 5, null)
  assert.deepEqual(s.comp, [{ start: 0, end: 3, takeId: 't2' }, { start: 5, end: 8, takeId: 't2' }])
  assert.equal(takeAt(s, 4), null)
})

test('a comp cannot play a take outside the span it was recorded over', () => {
  let s = addTake(undefined, take('t1', 2, 4))
  s = setComp(s, 0, 10, 't1')
  assert.deepEqual(s.comp, [{ start: 2, end: 6, takeId: 't1' }])
})

test('compClips are the audible pieces: right source offsets, seams faded, stable ids', () => {
  let s = addTake(undefined, take('t1', 0, 8))
  s = addTake(s, take('t2', 0, 8))
  s = setComp(s, 2, 4, 't1')
  const a = compClips(s)
  assert.equal(a.length, 3)
  assert.deepEqual(a.map((c) => [c.sourceUrl, c.timelineStart, c.trimStart, c.trimEnd]), [['/api/t2', 0, 0, 2], ['/api/t1', 2, 2, 4], ['/api/t2', 4, 4, 8]])
  assert.equal(a[0].fadeOutDuration, 0.01)
  assert.equal(a[1].fadeInDuration, 0.01)
  assert.equal(a[1].fadeOutDuration, 0.01)
  assert.equal(a[2].fadeInDuration, 0.01)
  assert.equal(a[0].fadeInDuration, undefined)
  assert.deepEqual(compClips(s).map((c) => c.id), a.map((c) => c.id))
  // total audible length = the span
  assert.equal(a.reduce((n, c) => n + (c.trimEnd - c.trimStart), 0), 8)
})

test('removing a take drops its segments; stored sets are read safely', () => {
  let s = addTake(undefined, take('t1', 0, 4))
  s = addTake(s, take('t2', 0, 4))
  s = removeTake(s, 't2')
  assert.equal(s.takes.length, 1)
  assert.deepEqual(s.comp, [])
  assert.equal(normalizeTakeSet(null), null)
  assert.equal(normalizeTakeSet({ takes: [], comp: [] }), null)
  const n = normalizeTakeSet({ takes: [take('t1', 0, 1), { id: 5 }], comp: [{ start: 0, end: 1, takeId: 't1' }, { start: 0, end: 1, takeId: 'gone' }] })
  assert.equal(n?.takes.length, 1)
  assert.equal(n?.comp.length, 1)
})
