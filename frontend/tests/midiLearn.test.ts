// MIDI learn (DAW-021, STU-028): CC parsing, mapping a controller to a parameter, and the listener with a fake Web MIDI.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { ccToParam, learnMapping, mappingsFor, normalizeMidiMap, parseCC, pruneMappings, removeMapping } from '../src/audio/midiLearn.ts'
import type { MidiMapping } from '../src/audio/midiLearn.ts'
import { useMidiLearn } from '../src/composables/useMidiLearn.ts'

test('parseCC reads only Control Change messages', () => {
  assert.deepEqual(parseCC([0xb2, 74, 100]), { channel: 3, cc: 74, value: 100 })
  assert.equal(parseCC([0x90, 60, 100]), null)
  assert.equal(parseCC([0xb0, 1]), null)
  assert.equal(parseCC(null), null)
})

test('a controller value maps over the parameter range (log for a cutoff, inverted on request)', () => {
  assert.equal(ccToParam({ param: 'volume' }, 0), 0)
  assert.equal(ccToParam({ param: 'volume' }, 127), 1.5)
  assert.equal(ccToParam({ param: 'pan' }, 127), 1)
  assert.ok(Math.abs(ccToParam({ param: 'pan' }, 63.5)) < 1e-9)
  assert.equal(ccToParam({ param: 'volume', invert: true }, 127), 0)
  const f = ccToParam({ param: 'filterFreq' }, 63.5)
  assert.ok(Math.abs(f - Math.sqrt(40 * 22000)) < 1, `cutoff mid ${f}`)
  assert.equal(ccToParam({ param: 'eqLow' }, 999), 12)
})

const m = (id: string, cc: number, laneId: string, param: MidiMapping['param'], channel = 0): MidiMapping => ({ id, cc, laneId, param, channel })

test('learning replaces an earlier mapping of the same controller or the same target', () => {
  let map = learnMapping([], m('1', 7, 'a', 'volume'))
  map = learnMapping(map, m('2', 10, 'a', 'pan'))
  map = learnMapping(map, m('3', 7, 'b', 'volume')) // same controller, new target
  assert.deepEqual(map.map((x) => x.id), ['2', '3'])
  map = learnMapping(map, m('4', 11, 'a', 'pan')) // same target, new controller
  assert.deepEqual(map.map((x) => x.id), ['3', '4'])
  assert.equal(mappingsFor(map, { channel: 5, cc: 7, value: 1 }).length, 1)
  assert.equal(mappingsFor([m('x', 7, 'a', 'pan', 2)], { channel: 1, cc: 7, value: 1 }).length, 0)
  assert.deepEqual(removeMapping(map, '3').map((x) => x.id), ['4'])
  assert.deepEqual(pruneMappings([m('1', 1, 'gone', 'pan'), m('2', 2, 'master', 'volume'), m('3', 3, 'a', 'pan')], ['a']).map((x) => x.id), ['2', '3'])
  assert.deepEqual(normalizeMidiMap([{ id: 'a', cc: 5, laneId: 'l', param: 'pan', channel: 3 }, { id: 'b', cc: 500, laneId: 'l', param: 'pan' }, { id: 'c', cc: 1, laneId: 'l', param: 'zzz' }]).map((x) => x.id), ['a'])
})

/** A fake Web MIDI input that delivers raw messages to its listeners. */
function fakeAccess() {
  const listeners: ((e: Event) => void)[] = []
  const input = {
    name: 'Fake Controller',
    addEventListener: (_t: string, f: (e: Event) => void) => { listeners.push(f) },
    removeEventListener: (_t: string, f: (e: Event) => void) => { const i = listeners.indexOf(f); if (i >= 0) listeners.splice(i, 1) },
  }
  const access = { inputs: new Map([['i', input]]), onstatechange: null } as unknown as MIDIAccess
  const send = (...d: number[]) => listeners.slice().forEach((f) => f({ data: Uint8Array.from(d) } as unknown as Event))
  return { access, send, listeners }
}

test('useMidiLearn: the next controller moved is tied to the waiting target, then drives it', async () => {
  const { access, send, listeners } = fakeAccess()
  let map: MidiMapping[] = []
  const applied: [string, string, number][] = []
  const l = useMidiLearn({ getMap: () => map, setMap: (x) => { map = x }, apply: (a, b, c) => applied.push([a, b, c]), newId: () => 'id1', requestAccess: async () => access })
  assert.equal(l.state.value, 'off')
  await l.start()
  assert.equal(l.state.value, 'on')
  assert.equal(l.deviceName.value, 'Fake Controller')
  send(0xb0, 21, 10) // nothing is waiting and nothing is mapped
  assert.deepEqual(applied, [])
  l.learn('lane1', 'volume')
  send(0x90, 60, 100) // a note is not a controller
  assert.equal(l.learning.value?.param, 'volume')
  send(0xb0, 21, 127)
  assert.equal(l.learning.value, null)
  assert.deepEqual(map.map((x) => [x.cc, x.laneId, x.param]), [[21, 'lane1', 'volume']])
  assert.deepEqual(applied.pop(), ['lane1', 'volume', 1.5])
  send(0xb0, 21, 0)
  assert.deepEqual(applied.pop(), ['lane1', 'volume', 0])
  send(0xb0, 22, 64) // an unmapped controller
  assert.equal(applied.length, 0)
  assert.equal(l.lastMessage.value, 'CC 22 ch 1 = 64')
  l.stop()
  assert.equal(listeners.length, 0)
  assert.equal(l.state.value, 'off')
})

test('useMidiLearn reports unsupported and denied access', async () => {
  const a = useMidiLearn({ getMap: () => [], setMap: () => {}, apply: () => {}, requestAccess: async () => { throw new Error('denied') } })
  await a.start()
  assert.equal(a.state.value, 'denied')
  const b = useMidiLearn({ getMap: () => [], setMap: () => {}, apply: () => {}, requestAccess: async () => ({ inputs: new Map(), onstatechange: null }) as unknown as MIDIAccess })
  await b.start()
  assert.equal(b.state.value, 'none')
})
