/**
 * A MIDI keyboard through Web MIDI (as the Notes page's piano, components/score/PianoInput.vue): access is asked for
 * only when `start()` is called (the user turned it on), every input is listened to. Messages go through
 * audio/midiInput.ts: note on / off (with the channel; a note released under the sustain pedal is held until it is
 * lifted), pitch bend, mod wheel, sustain and other controllers reach the optional callbacks, and `capture` records the
 * wheels and controllers with their time while a take runs. `state` is the device names, or why there is none.
 * Cleans up on unmount.
 */
import { getCurrentInstance, onBeforeUnmount, ref } from 'vue'
import { createMidiPerformance } from '../audio/midiInput.ts'
import type { MidiHandlers } from '../audio/midiInput.ts'

export type MidiState = 'off' | 'asking' | 'unsupported' | 'denied' | 'none' | 'on'

export function useMidiInput(on: MidiHandlers) {
  const state = ref<MidiState>('off')
  /** The connected inputs' names, joined. */
  const deviceName = ref('')
  let access: MIDIAccess | null = null
  /** Bumped by stop() and unmount: a late permission answer binds nothing. */
  let gen = 0
  const perf = createMidiPerformance(on)

  function onMessage(e: MIDIMessageEvent): void {
    if (e.data) perf.handle(e.data)
  }
  function bind(): void {
    if (!access) return
    const names: string[] = []
    access.inputs.forEach((input) => { input.onmidimessage = onMessage; names.push(input.name || 'MIDI') })
    deviceName.value = names.join(', ')
    state.value = names.length ? 'on' : 'none'
  }
  async function start(): Promise<void> {
    if (access) { bind(); return }
    if (typeof navigator === 'undefined' || !('requestMIDIAccess' in navigator)) { state.value = 'unsupported'; return }
    const my = ++gen
    state.value = 'asking'
    try {
      const a = await navigator.requestMIDIAccess()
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
    perf.releaseAll()
    if (access) {
      access.onstatechange = null
      access.inputs.forEach((i) => { i.onmidimessage = null })
    }
    access = null
    deviceName.value = ''
    state.value = 'off'
  }
  if (getCurrentInstance()) onBeforeUnmount(stop)
  return {
    state, deviceName, start, stop,
    /** Pitch-bend / mod-wheel / sustain / channel state, and the controller capture of a take. */
    performance: perf.state,
    startCapture: perf.startCapture,
    stopCapture: perf.stopCapture,
  }
}
