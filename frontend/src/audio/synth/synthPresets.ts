/** Factory presets (data only). Every preset is a complete-enough SynthPatch: missing fields fall back to the kernel's defaults. */
import type { SynthPatch } from './synthEngine.ts'

type Preset = Partial<SynthPatch> & { name: string }

export const SYNTH_PRESETS: Preset[] = [
  { name: 'Init Saw' },
  {
    name: 'Supersaw Lead', master: 0.4, poly: { voices: 8, steal: 'oldest' },
    osc: [{ wave: 'saw', level: 1, semis: 0, cents: 0, unison: 7, detune: 18, spread: 0.8, pw: 0.5, wt: 0 },
      { wave: 'saw', level: 0.5, semis: -12, cents: 5, unison: 3, detune: 10, spread: 0.5, pw: 0.5, wt: 0 }],
    ampEnv: { a: 0.01, d: 0.3, s: 0.8, r: 0.25 },
    filter: { type: 'lp', cutoff: 3500, res: 0.2, envAmt: 1.5, keyTrack: 0.5 }, fltEnv: { a: 0.01, d: 0.5, s: 0.3, r: 0.3 },
    mod: [{ src: 'lfo1', dst: 'pitch', amount: 0.12 }],
  },
  {
    name: 'Warm Pad', master: 0.45, poly: { voices: 8, steal: 'quietest' },
    osc: [{ wave: 'saw', level: 0.8, semis: 0, cents: -6, unison: 4, detune: 14, spread: 1, pw: 0.5, wt: 0 },
      { wave: 'tri', level: 0.6, semis: 12, cents: 7, unison: 2, detune: 8, spread: 0.7, pw: 0.5, wt: 0 }],
    ampEnv: { a: 0.8, d: 1, s: 0.8, r: 1.4 }, fltEnv: { a: 1.2, d: 2, s: 0.5, r: 1.5 },
    filter: { type: 'lp', cutoff: 1400, res: 0.15, envAmt: 1.2, keyTrack: 0.4 },
    lfo: [{ wave: 'tri', rate: 0.3, delay: 0.5 }, { wave: 'sine', rate: 5.5, delay: 1 }],
    mod: [{ src: 'lfo1', dst: 'cutoff', amount: 0.5 }, { src: 'lfo2', dst: 'pitch', amount: 0.1 }, { src: 'wheel', dst: 'cutoff', amount: 1 }],
  },
  {
    name: 'Pluck Bass', master: 0.55, poly: { voices: 4, steal: 'oldest' },
    osc: [{ wave: 'square', level: 0.8, semis: -12, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.4, wt: 0 },
      { wave: 'saw', level: 0.6, semis: -24, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }],
    ampEnv: { a: 0.002, d: 0.35, s: 0.0, r: 0.1 }, fltEnv: { a: 0.002, d: 0.25, s: 0.0, r: 0.1 },
    filter: { type: 'lp', cutoff: 250, res: 0.35, envAmt: 3.2, keyTrack: 0.3 },
    mod: [{ src: 'velocity', dst: 'cutoff', amount: 0.8 }],
  },
  {
    name: 'Wavetable Bell', master: 0.45, poly: { voices: 8, steal: 'oldest' },
    osc: [{ wave: 'wt', level: 1, semis: 0, cents: 0, unison: 2, detune: 6, spread: 0.6, pw: 0.5, wt: 0.1 },
      { wave: 'sine', level: 0.4, semis: 19, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }],
    ampEnv: { a: 0.003, d: 2.2, s: 0.0, r: 1.2 }, fltEnv: { a: 0.003, d: 1.5, s: 0.1, r: 0.5 },
    filter: { type: 'lp', cutoff: 5000, res: 0.1, envAmt: 0.5, keyTrack: 0.6 },
    mod: [{ src: 'ampEnv', dst: 'wtpos', amount: 0.9 }],
  },
  {
    name: 'Wobble Bass', master: 0.5, poly: { voices: 2, steal: 'oldest' },
    osc: [{ wave: 'saw', level: 0.9, semis: -12, cents: 0, unison: 3, detune: 9, spread: 0.3, pw: 0.5, wt: 0 },
      { wave: 'square', level: 0.5, semis: -24, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }],
    ampEnv: { a: 0.004, d: 0.1, s: 1, r: 0.12 },
    filter: { type: 'lp', cutoff: 300, res: 0.55, envAmt: 0, keyTrack: 0.2 },
    lfo: [{ wave: 'tri', rate: 3, delay: 0 }, { wave: 'sine', rate: 0.5, delay: 0 }],
    mod: [{ src: 'lfo1', dst: 'cutoff', amount: 2.2 }],
  },
  {
    name: 'Organ Wheel', master: 0.45, poly: { voices: 10, steal: 'oldest' },
    osc: [{ wave: 'wt', level: 0.9, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 1 },
      { wave: 'sine', level: 0.4, semis: 12, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }],
    ampEnv: { a: 0.006, d: 0.1, s: 1, r: 0.08 },
    lfo: [{ wave: 'sine', rate: 6.5, delay: 0.3 }, { wave: 'sine', rate: 0.5, delay: 0 }],
    mod: [{ src: 'lfo1', dst: 'amp', amount: 0.15 }, { src: 'wheel', dst: 'pitch', amount: 0.2 }],
  },
]

export function presetByName(name: string): Preset | undefined { return SYNTH_PRESETS.find((p) => p.name === name) }
