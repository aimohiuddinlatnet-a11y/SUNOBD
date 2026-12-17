/**
 * Live MIDI input as events (B-D1 / A-D06): note on and off with their channel, the sustain pedal (CC64: notes released
 * while it is down sound until it is lifted), the mod wheel (CC1), the pitch-bend wheel (14-bit, -1..1), any other
 * controller, and "all notes off". Pure (no Web MIDI), so it is checked with raw byte messages; composables/useMidiInput.ts
 * feeds it from the browser's inputs. The old handler read only 0x80 / 0x90 and dropped everything else, and the channel.
 */

export interface MidiHandlers {
  /** `velocity` is the raw 1..127 (what the callers always got). */
  noteOn(note: number, velocity: number, channel: number): void
  noteOff(note: number, channel: number): void
  /** -1..1 (centre 0), per channel. */
  pitchBend?(value: number, channel: number): void
  /** 0..1 */
  modWheel?(value: number, channel: number): void
  sustain?(down: boolean, channel: number): void
  controller?(cc: number, value: number, channel: number): void
}

export interface ControllerEvent {
  kind: 'cc' | 'bend'
  channel: number
  /** CC number for 'cc'. */
  cc?: number
  /** cc: 0..127 raw; bend: -1..1. */
  value: number
  /** Seconds on the capture clock. */
  t: number
}

export interface MidiPerformance {
  handle(data: ArrayLike<number>): void
  /** Releases every sounding note (also the ones the pedal holds). */
  releaseAll(): void
  readonly state: { sustain: boolean[]; mod: number[]; bend: number[] }
  /** Controller events since `startCapture` (null when not capturing). */
  readonly captured: ControllerEvent[] | null
  startCapture(): void
  stopCapture(): ControllerEvent[]
}

export function createMidiPerformance(on: MidiHandlers, clock: () => number = () => Date.now() / 1000): MidiPerformance {
  const sustain = Array<boolean>(16).fill(false)
  const mod = Array<number>(16).fill(0)
  const bend = Array<number>(16).fill(0)
  /** Notes struck and not yet released at the key (down) and notes released at the key while the pedal held them. */
  const down = new Set<string>()
  const pedalled = new Set<string>()
  let captured: ControllerEvent[] | null = null
  let t0 = 0
  const key = (ch: number, n: number): string => `${ch}:${n}`
  const log = (e: Omit<ControllerEvent, 't'>): void => { if (captured) captured.push({ ...e, t: clock() - t0 }) }

  function release(k: string): void {
    const [ch, n] = k.split(':').map(Number)
    on.noteOff(n, ch)
  }
  function handle(d: ArrayLike<number>): void {
    if (!d || d.length < 1) return
    const status = d[0] & 0xf0
    const ch = d[0] & 0x0f
    if (d[0] >= 0xf0) return // system messages
    const d1 = d[1] ?? 0
    const d2 = d[2] ?? 0
    if (status === 0x90 && d2 > 0) {
      const k = key(ch, d1)
      // struck again while its release was held by the pedal: the old voice ends first
      if (pedalled.delete(k)) release(k)
      down.add(k)
      on.noteOn(d1, d2, ch)
    } else if (status === 0x80 || status === 0x90) {
      const k = key(ch, d1)
      if (!down.delete(k)) return
      if (sustain[ch]) pedalled.add(k)
      else on.noteOff(d1, ch)
    } else if (status === 0xe0) {
      const v = (((d2 & 0x7f) << 7) | (d1 & 0x7f)) - 8192
      const value = Math.max(-1, Math.min(1, v / (v < 0 ? 8192 : 8191)))
      bend[ch] = value
      on.pitchBend?.(value, ch)
      log({ kind: 'bend', channel: ch, value })
    } else if (status === 0xb0) {
      if (d1 === 64) {
        const isDown = d2 >= 64
        sustain[ch] = isDown
        on.sustain?.(isDown, ch)
        if (!isDown) for (const k of [...pedalled]) if (Number(k.split(':')[0]) === ch) { pedalled.delete(k); release(k) }
      } else if (d1 === 1) {
        mod[ch] = d2 / 127
        on.modWheel?.(mod[ch], ch)
      } else if (d1 === 123 || d1 === 120) {
        for (const k of [...down, ...pedalled]) if (Number(k.split(':')[0]) === ch) release(k)
        for (const k of [...down]) if (Number(k.split(':')[0]) === ch) down.delete(k)
        for (const k of [...pedalled]) if (Number(k.split(':')[0]) === ch) pedalled.delete(k)
      }
      on.controller?.(d1, d2, ch)
      log({ kind: 'cc', channel: ch, cc: d1, value: d2 })
    }
  }
  return {
    handle,
    releaseAll() {
      for (const k of new Set([...down, ...pedalled])) release(k)
      down.clear(); pedalled.clear()
    },
    state: { sustain, mod, bend },
    get captured() { return captured },
    startCapture() { captured = []; t0 = clock() },
    stopCapture() { const out = captured ?? []; captured = null; return out },
  }
}
