// Timeline markers (DAW-011).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { addMarker, markerAt, markersToText, moveMarker, nextMarker, nextMarkerName, normalizeMarkers, prevMarker, removeMarker, renameMarker } from '../src/audio/markers.ts'

test('markers are kept sorted and named in turn', () => {
  let m = addMarker([], 8, 'a')
  m = addMarker(m, 2, 'b')
  m = addMarker(m, 5, 'c', 'Chorus', true)
  assert.deepEqual(m.map((x) => x.t), [2, 5, 8])
  assert.deepEqual(m.map((x) => x.name), ['Marker 2', 'Chorus', 'Marker 1'])
  assert.equal(nextMarkerName(m), 'Marker 3')
  assert.equal(m[1].section, true)
  assert.equal(addMarker([], -5, 'z')[0].t, 0)
})

test('rename, move and remove', () => {
  let m = addMarker(addMarker([], 1, 'a', 'One'), 4, 'b', 'Two')
  m = renameMarker(m, 'a', '  Verse 1 ')
  assert.equal(m[0].name, 'Verse 1')
  assert.equal(renameMarker(m, 'a', '   ')[0].name, 'Verse 1')
  m = moveMarker(m, 'a', 9)
  assert.deepEqual(m.map((x) => x.id), ['b', 'a'])
  assert.deepEqual(removeMarker(m, 'b').map((x) => x.id), ['a'])
})

test('next, previous and the marker a time is in', () => {
  const m = addMarker(addMarker(addMarker([], 2, 'a', 'A'), 6, 'b', 'B'), 10, 'c', 'C')
  assert.equal(nextMarker(m, 0)?.id, 'a')
  assert.equal(nextMarker(m, 2)?.id, 'b') // standing on a marker moves on from it
  assert.equal(nextMarker(m, 10), null)
  assert.equal(prevMarker(m, 10)?.id, 'b')
  assert.equal(prevMarker(m, 1), null)
  assert.equal(markerAt(m, 7)?.id, 'b')
  assert.equal(markerAt(m, 1), null)
})

test('stored markers are read safely and listed as text', () => {
  const n = normalizeMarkers([{ id: 'x', t: 61.5, name: ' Bridge ' }, { id: 'x', t: 1, name: 'dup' }, { id: 'y', t: 'no', name: 'bad' }, { id: 'z', t: -3, name: '' }, null])
  assert.deepEqual(n.map((m) => [m.id, m.t, m.name]), [['z', 0, 'Marker'], ['x', 61.5, 'Bridge']])
  assert.equal(markersToText(n), '0:00.000 Marker\n1:01.500 Bridge')
  assert.deepEqual(normalizeMarkers(undefined), [])
})
