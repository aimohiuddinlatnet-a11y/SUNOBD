/** Typed wrapper over the synth kernel text (synthSource.ts). The kernel is evaluated with `new Function`, exactly as the worklet runs it. */
import { SYNTH_SOURCE, SYNTH_PROCESSOR_NAME, synthWorkletSource } from './synthSource.ts'

export type OscWave = 'saw' | 'square' | 'tri' | 'sine' | 'wt'
export type LfoWave = 'sine' | 'tri' | 'saw' | 'square' | 'sh'
export type FilterType = 'lp' | 'hp' | 'bp'
export type ModSource = 'lfo1' | 'lfo2' | 'ampEnv' | 'fltEnv' | 'velocity' | 'key' | 'wheel' | 'bend'
export type ModDest = 'pitch' | 'cutoff' | 'res' | 'amp' | 'detune' | 'pan' | 'wtpos' | 'pw'

export interface OscPatch { wave: OscWave; level: number; semis: number; cents: number; unison: number; detune: number; spread: number; pw: number; wt: number }
export interface Adsr { a: number; d: number; s: number; r: number }
export interface LfoPatch { wave: LfoWave; rate: number; delay: number }
export interface ModSlot { src: ModSource; dst: ModDest; amount: number }
export interface SynthPatch {
  name: string
  master: number
  bendRange: number
  poly: { voices: number; steal: 'oldest' | 'quietest' }
  osc: [OscPatch, OscPatch]
  ampEnv: Adsr
  fltEnv: Adsr
  filter: { type: FilterType; cutoff: number; res: number; envAmt: number; keyTrack: number }
  lfo: [LfoPatch, LfoPatch]
  mod: ModSlot[]
}
export interface SynthNote { note: number; start: number; duration: number; velocity?: number }
export interface Rendered { left: Float32Array; right: Float32Array; sampleRate: number }

export interface SynthInstance {
  setPatch(p: Partial<SynthPatch>): void
  getPatch(): SynthPatch
  noteOn(note: number, velocity: number): void
  noteOff(note: number): void
  setSustain(down: boolean): void
  allNotesOff(): void
  render(l: Float32Array, r: Float32Array, start: number, len: number): void
  setWheel(v: number): void
  setBend(v: number): void
  voiceCount(): number
  heldCount(): number
  sampleRate: number
}
export interface SynthKernel {
  createSynth(sampleRate: number, seed?: number): SynthInstance
  renderNotes(sampleRate: number, patch: Partial<SynthPatch>, notes: SynthNote[], seconds: number, seed?: number): Rendered
  defaultPatch(): SynthPatch
}

export const MAX_MOD_SLOTS = 8
export const MOD_SOURCES: ModSource[] = ['lfo1', 'lfo2', 'ampEnv', 'fltEnv', 'velocity', 'key', 'wheel', 'bend']
export const MOD_DESTS: ModDest[] = ['pitch', 'cutoff', 'res', 'amp', 'detune', 'pan', 'wtpos', 'pw']

let kernel: SynthKernel | null = null
export function loadSynth(): SynthKernel {
  if (!kernel) kernel = new Function(`${SYNTH_SOURCE}\nreturn { createSynth: createSynth, renderNotes: renderNotes, defaultPatch: defaultPatch };`)() as SynthKernel
  return kernel
}
export { SYNTH_SOURCE, SYNTH_PROCESSOR_NAME, synthWorkletSource }
