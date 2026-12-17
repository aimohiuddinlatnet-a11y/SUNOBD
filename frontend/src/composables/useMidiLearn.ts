/**
 * MIDI learn (DAW-021, STU-028): listens to every MIDI input for Control Change messages (its own listener: it does
 * not take the keyboard's `onmidimessage` slot from useMidiInput). While a target is waiting, the next controller
 * moved is tied to it; otherwise the mapped controllers drive their parameters through `apply`. Web MIDI access is
 * asked for only when `start()` is called, from a click.
 */
import { getCurrentInstance, onBeforeUnmount, ref } from 'vue'
import { ccToParam, learnMapping, mappingsFor, parseCC } from '../audio/midiLearn.ts'
import type { MidiMapping } from '../audio/midiLearn.ts'
import type { AutoParamId } from '../audio/automation.ts'

export type MidiLearnState = 'off' | 'asking' | 'unsupported' | 'denied' | 'none' | 'on'

export interface MidiLearnDeps {
  getMap(): MidiMapping[]
  setMap(map: MidiMapping[]): void
  /** A mapped controller moved: the parameter's new value. */
  apply(laneId: string, param: AutoParamId, value: number): void
  newId?(): string
  requestAccess?(): Promise<MIDIAccess>
}

export function useMidiLearn(deps: MidiLearnDeps) {
  const state = ref<MidiLearnState>('off')
  const deviceName = ref('')
  /** The target waiting for a controller. */
  const learning = ref<{ laneId: string; param: AutoParamId } | null>(null)
  /** The last controller seen, for the display ("CC 74 ch 1 = 64"). */
  const lastMessage = ref('')
  let access: MIDIAccess | null = null
  let gen = 0
  const bound = new Set<MIDIInput>()

  function onMessage(e: Event): void {
    const msg = parseCC((e as MIDIMessageEvent).data)
    if (!msg) return
    lastMessage.value = `CC ${msg.cc} ch ${msg.channel} = ${msg.value}`
    const target = learning.value
    if (target) {
      const m: MidiMapping = { id: deps.newId ? deps.newId() : crypto.randomUUID(), channel: msg.channel, cc: msg.cc, laneId: target.laneId, param: target.param }
      deps.setMap(learnMapping(deps.getMap(), m))
      learning.value = null
      deps.apply(target.laneId, target.param, ccToParam(m, msg.value))
      return
    }
    for (const m of mappingsFor(deps.getMap(), msg)) deps.apply(m.laneId, m.param, ccToParam(m, msg.value))
  }

  function bind(): void {
    if (!access) return
    const names: string[] = []
    access.inputs.forEach((input) => {
      if (!bound.has(input)) { input.addEventListener('midimessage', onMessage); bound.add(input) }
      names.push(input.name || 'MIDI')
    })
    deviceName.value = names.join(', ')
    state.value = names.length ? 'on' : 'none'
  }

  async function start(): Promise<void> {
    if (access) { bind(); return }
    const req = deps.requestAccess ?? (typeof navigator !== 'undefined' && 'requestMIDIAccess' in navigator ? () => navigator.requestMIDIAccess() : null)
    if (!req) { state.value = 'unsupported'; return }
    const my = ++gen
    state.value = 'asking'
    try {
      const a = await req()
      if (my !== gen) return
      access = a
      access.onstatechange = () => bind()
      bind()
    } catch {
      if (my === gen) state.value = 'denied'
    }
  }

  function stop(): void {
    gen++
    for (const i of bound) i.removeEventListener('midimessage', onMessage)
    bound.clear()
    if (access) access.onstatechange = null
    access = null
    deviceName.value = ''
    learning.value = null
    state.value = 'off'
  }

  function learn(laneId: string, param: AutoParamId): void { learning.value = { laneId, param } }
  function cancelLearn(): void { learning.value = null }

  if (getCurrentInstance()) onBeforeUnmount(stop)
  return { state, deviceName, learning, lastMessage, start, stop, learn, cancelLearn }
}
