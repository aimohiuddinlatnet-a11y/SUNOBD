// Small helpers shared by the Voice Lab components.
import { VoiceApiError } from '../api/voice'

export interface Shown { code: string; text: string; hint: string; raw: string }

/** A translated, honest sentence for an L23 error. The backend's own message stays available as `raw`. */
export function describeError(e: unknown, t: (k: string) => string, te: (k: string) => boolean): Shown {
  if (e instanceof VoiceApiError) {
    const key = `voiceLab.err.${e.code}`
    return { code: e.code, text: te(key) ? t(key) : t('voiceLab.err.generic'), hint: e.hint, raw: e.message }
  }
  const raw = e instanceof Error ? `${e.name}: ${e.message}` : String(e)
  return { code: 'CLIENT', text: t('voiceLab.err.generic'), hint: '', raw }
}

const NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
/** MIDI 60 -> C4. */
export function midiName(n: number): string {
  return `${NOTES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`
}

export function fmtTime(s: number): string {
  const m = Math.floor(s / 60)
  return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`
}
