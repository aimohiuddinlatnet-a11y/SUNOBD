// B-D1 / A-D06: MIDI input keeps channel, sustain, mod wheel and pitch bend (mock Web MIDI device, raw bytes).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createMidiPerformance } from '../src/audio/midiInput.ts'
import { useMidiInput } from '../src/composables/useMidiInput.ts'

function rig() {
  const log: string[] = []
  const perf = createMidiPerformance({
    noteOn: (n, v, c) => log.push(`on ${n} v${v} ch${c}`),
    noteOff: (n, c) => log.push(`off ${n} ch${c}`),
    pitchBend: (v, c) => log.push(`bend ${v.toFixed(4)} ch${c}`),
    modWheel: (v, c) => log.push(`mod ${v.toFixed(3)} ch${c}`),
    sustain: (d, c) => log.push(`sus ${d} ch${c}`),
    controller: (cc, v, c) => log.push(`cc${cc}=${v} ch${c}`),
  }, (() => { let t = 0; return () => (t += 0.5) })())
  return { log, perf }
}

test('channel is passed through on note on and off (was dropped: always channel 0)', () => {
  const { log, perf } = rig()
  perf.handle([0x92, 60, 100]); perf.handle([0x82, 60, 0]); perf.handle([0x93, 64, 90]); perf.handle([0x93, 64, 0])
  assert.deepEqual(log, ['on 60 v100 ch2', 'off 60 ch2', 'on 64 v90 ch3', 'off 64 ch3'])
})

test('pitch bend: 14-bit, centre 0, full up +1, full down -1', () => {
  const { log, perf } = rig()
  perf.handle([0xe0, 0x00, 0x40]) // 8192 centre
  perf.handle([0xe0, 0x7f, 0x7f]) // 16383
  perf.handle([0xe0, 0x00, 0x00]) // 0
  perf.handle([0xe1, 0x00, 0x60]) // channel 1, +half
  assert.deepEqual(log, ['bend 0.0000 ch0', 'bend 1.0000 ch0', 'bend -1.0000 ch0', 'bend 0.5001 ch1'])
  assert.equal(perf.state.bend[0], -1)
})

test('mod wheel CC1 scales 0..1 and other controllers reach the controller callback', () => {
  const { log, perf } = rig()
  perf.handle([0xb0, 1, 90]); perf.handle([0xb0, 7, 100])
  assert.deepEqual(log, ['mod 0.709 ch0', 'cc1=90 ch0', 'cc7=100 ch0'])
})

test('sustain pedal: a note released under the pedal sounds until it is lifted; re-strike ends the old voice first', () => {
  const { log, perf } = rig()
  perf.handle([0xb0, 64, 127])
  perf.handle([0x90, 60, 80]); perf.handle([0x80, 60, 0])
  assert.ok(!log.some((l) => l.startsWith('off')), 'no release yet')
  perf.handle([0x90, 60, 70]) // struck again while held by the pedal
  assert.deepEqual(log.filter((l) => /^(on|off)/.test(l)), ['on 60 v80 ch0', 'off 60 ch0', 'on 60 v70 ch0'])
  perf.handle([0x80, 60, 0])
  perf.handle([0xb0, 64, 0])
  assert.equal(log.filter((l) => l.startsWith('off')).length, 2)
  assert.equal(perf.state.sustain[0], false)
})

test('sustain is per channel; all-notes-off releases pedalled and held notes', () => {
  const { log, perf } = rig()
  perf.handle([0xb1, 64, 100])
  perf.handle([0x90, 60, 80]); perf.handle([0x80, 60, 0]) // ch0: no pedal -> off at once
  perf.handle([0x91, 62, 80]); perf.handle([0x81, 62, 0]) // ch1: pedalled
  assert.deepEqual(log.filter((l) => l.startsWith('off')), ['off 60 ch0'])
  perf.handle([0x90, 65, 80])
  perf.handle([0xb1, 123, 0]); perf.handle([0xb0, 123, 0])
  assert.deepEqual(log.filter((l) => l.startsWith('off')), ['off 60 ch0', 'off 62 ch1', 'off 65 ch0'])
})

test('capture records wheels and controllers with their time; a note-off of an unknown note is ignored', () => {
  const { perf } = rig()
  perf.handle([0xe0, 0, 0x60])
  perf.startCapture()
  perf.handle([0xe0, 0, 0x60]); perf.handle([0xb0, 1, 64]); perf.handle([0x80, 50, 0])
  const got = perf.stopCapture()
  assert.deepEqual(got.map((e) => [e.kind, e.channel, e.cc ?? null, Math.round(e.value * 1000) / 1000]), [['bend', 0, null, 0.5], ['cc', 0, 1, 64]])
  assert.ok(got[1].t > got[0].t)
  assert.equal(perf.captured, null)
})

test('useMidiInput through a mock Web MIDI device: notes, pedal, wheel and channel arrive', async () => {
  const sent: string[] = []
  let handler: ((e: { data: Uint8Array }) => void) | null = null
  const input = { name: 'Mock keys', set onmidimessage(h: typeof handler) { handler = h } }
  const access = { inputs: new Map([['a', input]]), onstatechange: null }
  Object.defineProperty(globalThis.navigator, 'requestMIDIAccess', { value: async () => access, configurable: true })
  const m = useMidiInput({
    noteOn: (n, v, c) => sent.push(`on ${n} ${v} ${c}`), noteOff: (n, c) => sent.push(`off ${n} ${c}`),
    pitchBend: (v) => sent.push(`bend ${v.toFixed(2)}`), modWheel: (v) => sent.push(`mod ${v.toFixed(2)}`), sustain: (d) => sent.push(`sus ${d}`),
  })
  await m.start()
  assert.equal(m.state.value, 'on')
  const send = (...b: number[]) => handler!({ data: new Uint8Array(b) })
  send(0xb3, 64, 127); send(0xb0, 1, 127); send(0xe0, 0x7f, 0x7f); send(0x93, 60, 100); send(0x83, 60, 0); send(0xb3, 64, 0)
  assert.deepEqual(sent, ['sus true', 'mod 1.00', 'bend 1.00', 'on 60 100 3', 'sus false', 'off 60 3'])
  m.stop()
  assert.equal(m.state.value, 'off')
})
