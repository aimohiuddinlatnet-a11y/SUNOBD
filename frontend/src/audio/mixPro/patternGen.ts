/**
 * Deterministic note patterns for the assistant's `add_note_clip` operation (DAW-027 / STU-035): chords, a bass line, an
 * arpeggio, a basic drum beat. Bounded and rule-based (no model, no randomness): the same request gives the same notes, so a
 * plan can be reviewed, confirmed and compared by its hash. Times are in source seconds at the project tempo, as a note
 * clip keeps them (`originalBpm`), 4/4.
 */
import type { MidiNote } from '../miniMidiPlayer'

export const PATTERNS = ['chords', 'bass', 'arpeggio', 'drums_basic', 'drums_four'] as const
export type PatternName = (typeof PATTERNS)[number]
export const isDrumPattern = (p: string): boolean => p.startsWith('drums_')

const MAJOR = [0, 2, 4, 5, 7, 9, 11]
const MINOR = [0, 2, 3, 5, 7, 8, 10]
/** Scale degrees (0-based) of a four-bar progression: I V vi IV in major, i VI III VII in minor. */
const PROG = { major: [0, 4, 5, 3], minor: [0, 5, 2, 6] }

const scaleNote = (root: number, mode: 'major' | 'minor', degree: number): number => {
  const sc = mode === 'minor' ? MINOR : MAJOR
  return root + sc[((degree % 7) + 7) % 7] + 12 * Math.floor(degree / 7)
}
/** Triad on a scale degree: root, third and fifth of the scale. */
const triad = (root: number, mode: 'major' | 'minor', degree: number): number[] => [0, 2, 4].map((k) => scaleNote(root, mode, degree + k))

export function generatePattern(pattern: PatternName, root: number, mode: 'major' | 'minor', bars: number, bpm: number): MidiNote[] {
  const beat = 60 / (bpm || 120)
  const bar = 4 * beat
  const notes: MidiNote[] = []
  const add = (note: number, start: number, dur: number, velocity: number, channel = 0): void => {
    if (note < 0 || note > 127) return
    notes.push({ note, startSec: Math.round(start * 1e6) / 1e6, durationSec: Math.round(dur * 1e6) / 1e6, velocity, channel })
  }
  const prog = PROG[mode]
  for (let b = 0; b < bars; b++) {
    const deg = prog[b % prog.length]
    const t0 = b * bar
    if (pattern === 'chords') {
      for (const n of triad(root, mode, deg)) add(n, t0, bar * 0.95, 88)
    } else if (pattern === 'bass') {
      const r = scaleNote(root - 12, mode, deg)
      for (let i = 0; i < 8; i++) add(i % 4 === 3 ? r + 12 : r, t0 + i * beat / 2, beat * 0.45, i % 2 === 0 ? 100 : 80)
    } else if (pattern === 'arpeggio') {
      const tones = triad(root, mode, deg)
      const seq = [tones[0], tones[1], tones[2], tones[1] + 12 > 127 ? tones[1] : tones[1] + 12]
      for (let i = 0; i < 16; i++) add(seq[i % 4], t0 + i * beat / 4, beat * 0.22, i % 4 === 0 ? 100 : 78)
    } else if (pattern === 'drums_basic') {
      for (const k of [0, 2]) add(36, t0 + k * beat, beat * 0.25, 110, 9)
      for (const k of [1, 3]) add(38, t0 + k * beat, beat * 0.25, 100, 9)
      for (let i = 0; i < 8; i++) add(42, t0 + i * beat / 2, beat * 0.2, i % 2 === 0 ? 90 : 70, 9)
    } else {
      for (let k = 0; k < 4; k++) add(36, t0 + k * beat, beat * 0.25, 112, 9)
      for (const k of [1, 3]) add(39, t0 + k * beat, beat * 0.25, 96, 9)
      for (let k = 0; k < 4; k++) add(42, t0 + k * beat + beat / 2, beat * 0.2, 84, 9)
    }
  }
  return notes
}
