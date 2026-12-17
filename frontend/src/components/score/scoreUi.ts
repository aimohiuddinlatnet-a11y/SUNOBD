import { ref, watch } from 'vue'
import { T32, TICKS_PER_WHOLE, TPQ, sectionTypeFromTag } from '../../audio/score'
import { i18n } from '../../i18n'
import { cssVar, useThemeRevision } from '../../theme/cssVars'
import type { Score, Section, SectionType } from '../../audio/score'

/** Shared bits of the note editor's UI: lengths, grids, section colours, labels, time. */

export const DURATIONS: { ticks: number; label: string; key: string }[] = [
  { ticks: 2 * T32, label: '1/16', key: '1' },
  { ticks: 4 * T32, label: '1/8', key: '2' },
  { ticks: 8 * T32, label: '1/4', key: '3' },
  { ticks: 16 * T32, label: '1/2', key: '4' },
  { ticks: 32 * T32, label: '1', key: '5' },
]

/** Triplet lengths (three in the time of two): an eighth and a sixteenth triplet. */
export const TRIPLET_DURATIONS: { ticks: number; label: string }[] = [
  { ticks: TPQ / 3, label: '1/8' },
  { ticks: TPQ / 6, label: '1/16' },
]

export const GRIDS: { ticks: number; label: string }[] = [
  { ticks: T32, label: '1/32' },
  { ticks: 2 * T32, label: '1/16' },
  { ticks: 4 * T32, label: '1/8' },
  { ticks: 8 * T32, label: '1/4' },
  { ticks: 16 * T32, label: '1/2' },
  { ticks: 32 * T32, label: '1' },
]

/** Triplet grids: the beat cut in three eighths or six sixteenths (counted from each bar line). */
export const TRIPLET_GRIDS: { ticks: number; label: string }[] = TRIPLET_DURATIONS

/** "т" in Russian, "T" in English: the mark after a triplet length ("1/8т"). */
export const tripletMark = (): string => i18n.global.t('score.tools.tripletMark')

export function durLabel(ticks: number): string {
  const d = DURATIONS.find((x) => x.ticks === ticks)
  if (d) return d.label
  // triplet lengths: a half, quarter, eighth, sixteenth, 32nd triplet
  if (ticks % T32 !== 0) {
    const whole = (32 * T32 * 2) / 3
    for (const den of [2, 4, 8, 16, 32]) if (ticks * den === whole) return `1/${den}${tripletMark()}`
  }
  // dotted and other lengths as a fraction of a whole
  let n = ticks
  let den = TICKS_PER_WHOLE
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a)
  const g = gcd(n, den)
  n /= g
  den /= g
  return den === 1 ? String(n) : `${n}/${den}`
}

/** Section colours: [background, text] as tokens (--sec-*-bg / -fg, one set per theme in theme/tokens.css). Each type keeps
 *  its own hue so the ribbon reads at a glance; canvas code resolves them with sectionBg(). */
export const SECTION_COLORS: Record<SectionType, [string, string]> = {
  intro: ['var(--sec-intro-bg)', 'var(--sec-intro-fg)'],
  verse: ['var(--sec-verse-bg)', 'var(--sec-verse-fg)'],
  'pre-chorus': ['var(--sec-pre-bg)', 'var(--sec-pre-fg)'],
  chorus: ['var(--sec-chorus-bg)', 'var(--sec-chorus-fg)'],
  bridge: ['var(--sec-bridge-bg)', 'var(--sec-bridge-fg)'],
  interlude: ['var(--sec-interlude-bg)', 'var(--sec-interlude-fg)'],
  outro: ['var(--sec-outro-bg)', 'var(--sec-outro-fg)'],
}

/** The resolved section background for canvas code (the token's value in the current theme). */
export function sectionBg(type: SectionType): string {
  return cssVar(SECTION_COLORS[type][0].slice(4, -1), '#334155')
}

/** Canvas palette of the note editor: each key is a --sc-* token with its dark value (used before styles load). */
export const SC_SPEC = {
  surface: ['--sc-surface', '#14141b'],
  rowBlack: ['--sc-row-black', 'rgba(0,0,0,0.18)'],
  rowTonic: ['--sc-row-tonic', 'rgba(230,107,48,0.11)'],
  rowScale: ['--sc-row-scale', 'rgba(230,107,48,0.055)'],
  rowC: ['--sc-row-c', 'rgba(148,163,184,0.1)'],
  gridSub: ['--sc-grid-sub', '#1d1d26'],
  gridBeat: ['--sc-grid-beat', '#262632'],
  gridBar: ['--sc-grid-bar', '#6a6a7c'],
  endShade: ['--sc-end-shade', 'rgba(0,0,0,0.35)'],
  loop: ['--sc-loop', 'rgba(56,189,248,0.05)'],
  playBar: ['--sc-play-bar', 'rgba(255,255,255,0.028)'],
  keyWhite: ['--sc-key-white', '#d6d6e0'],
  keyWhiteHot: ['--sc-key-white-hot', '#ffd2b8'],
  keyBlack: ['--sc-key-black', '#24242e'],
  keySep: ['--sc-key-sep', 'rgba(0,0,0,0.25)'],
  keyEdge: ['--sc-key-edge', '#22222c'],
  keyLabel: ['--sc-key-label', '#3a3a48'],
  oorHatch: ['--sc-oor-hatch', 'rgba(239,68,68,0.1)'],
  oorLine: ['--sc-oor-line', 'rgba(239,68,68,0.35)'],
  oorKey: ['--sc-oor-key', 'rgba(239,68,68,0.75)'],
  oorText: ['--sc-oor-text', '#fca5a5'],
  oorLabelBg: ['--sc-oor-label-bg', 'rgba(20,20,27,0.85)'],
  playhead: ['--sc-playhead', '#ef4444'],
  cursor: ['--sc-cursor', 'rgba(239,68,68,0.45)'],
  noteIns: ['--sc-note-ins', '#2dd4bf'],
  noteInsText: ['--sc-note-ins-text', '#063b36'],
  noteVocalText: ['--sc-note-vocal-text', 'rgba(255,255,255,0.92)'],
  sel: ['--sc-sel', '#ffffff'],
  marqueeEdge: ['--sc-marquee-edge', 'rgba(247,160,114,0.9)'],
  ghostFill: ['--sc-ghost-fill', 'rgba(255,255,255,0.12)'],
  popBg: ['--sc-pop-bg', '#0b0b10'],
  popText: ['--sc-pop-text', '#e4e4ec'],
  popEdge: ['--sc-pop-edge', '#3a3a48'],
  ruler: ['--sc-ruler', '#17171f'],
  panel: ['--color-panel', '#1a1a22'],
} as const

export type ScorePalette = Record<keyof typeof SC_SPEC, string>

/** The note editor's canvas colours in the current theme. Read on each draw (cheap), so a theme switch shows at once. */
export function scorePalette(): ScorePalette {
  const out = {} as ScorePalette
  for (const k of Object.keys(SC_SPEC) as (keyof typeof SC_SPEC)[]) out[k] = cssVar(SC_SPEC[k][0], SC_SPEC[k][1])
  return out
}

/** Literal colours of the dark design that the note editor's SVG templates spell out, mapped to their tokens. */
const LITERAL_TOKEN: Record<string, string> = {
  '#e4e4ec': '--color-text', '#9a9aab': '--color-text-dim', '#8a8a9c': '--color-text-dim', '#6e6e80': '--color-text-dim',
  '#a9a9bb': '--color-text-dim', '#f7a072': '--color-accent', '#fca5a5': '--sc-oor-text', '#ef4444': '--sc-playhead',
  '#2dd4bf': '--sc-note-ins', '#24242e': '--sc-key-black', '#17171f': '--sc-ruler', '#1d1d26': '--sc-grid-sub',
  '#2c2c38': '--sc-grid-beat', '#3a3a4a': '--sc-grid-bar', '#4a4a5c': '--sc-grid-bar', '#6b6b82': '--sc-grid-bar',
  '#3a3a48': '--sc-edge-strong', '#d6d6e0': '--sc-key-white', '#1a1a22': '--color-panel', '#22222c': '--sc-key-edge',
  '#0b0b10': '--sc-pop-bg', '#fcd0a1': '--sc-syn-ch', 'rgba(230,107,48,.18)': '--sc-row-tonic', '#ffffff': '--sc-sel',
  '#e66b30': '--color-brand', '#f28c5a': '--color-accent1-text', 'rgba(230,107,48,.22)': '--sc-row-tonic',
  'rgba(255,255,255,.045)': '--sc-grid-sub',
}

/** A colour for an SVG template: a dark-design literal becomes its token's value in the current theme. The returned
 *  function reads the theme revision, so the template re-renders on a theme switch. Unmapped colours pass through. */
export function useScoreColor(): (c: string) => string {
  const rev = useThemeRevision()
  return (c: string) => {
    void rev.value
    const tok = LITERAL_TOKEN[c]
    return tok ? cssVar(tok, c) : c
  }
}

/** The English tag YuE2 and the lyrics use: "Pre-Chorus". */
export const SECTION_TAGS: Record<SectionType, string> = {
  intro: 'Intro', verse: 'Verse', 'pre-chorus': 'Pre-Chorus', chorus: 'Chorus', bridge: 'Bridge', interlude: 'Interlude', outro: 'Outro',
}

type T = (key: string, named?: Record<string, unknown>) => string

/** "Куплет 2" (a number only when the type comes more than once), or the user's own label. */
export function sectionLabel(score: Score, s: Section, t: T): string {
  // a label that is only the lyrics' tag ("Verse 1", "Final Chorus") reads better in the app's language
  if (s.label && sectionTypeFromTag(s.label) !== s.type) return s.label
  const same = score.sections.filter((x) => x.type === s.type)
  const name = t(`score.sectionTypes.${s.type}`)
  return same.length > 1 ? `${name} ${same.indexOf(s) + 1}` : name
}

export function fmtTime(sec: number): string {
  const s = Math.max(0, Math.round(sec))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

export const isBlackKey = (p: number): boolean => [1, 3, 6, 8, 10].includes(((p % 12) + 12) % 12)

/** The 12 tonics as the key picker shows them, with the spelling the key takes in major and in minor. */
export const TONICS: { label: string; major: string; minor: string }[] = [
  { label: 'C', major: 'C', minor: 'C' },
  { label: 'C♯', major: 'Db', minor: 'C#' },
  { label: 'D', major: 'D', minor: 'D' },
  { label: 'E♭', major: 'Eb', minor: 'Eb' },
  { label: 'E', major: 'E', minor: 'E' },
  { label: 'F', major: 'F', minor: 'F' },
  { label: 'F♯', major: 'F#', minor: 'F#' },
  { label: 'G', major: 'G', minor: 'G' },
  { label: 'A♭', major: 'Ab', minor: 'G#' },
  { label: 'A', major: 'A', minor: 'A' },
  { label: 'B♭', major: 'Bb', minor: 'Bb' },
  { label: 'B', major: 'B', minor: 'B' },
]

/** Lyrics split into sections with their sung lines (the text, not just the count): the properties panel shows the
 *  line under the selected notes. */
export function lyricsBlocks(lyrics: string, typeOf: (tag: string) => SectionType | null): { type: SectionType; tag: string; lines: string[] }[] {
  const out: { type: SectionType; tag: string; lines: string[] }[] = []
  let cur: { type: SectionType; tag: string; lines: string[] } | null = null
  for (const raw of (lyrics || '').split(/\r?\n/)) {
    const line = raw.trim()
    if (!line) continue
    const tag = line.match(/^\[([^\]]+)\]$/) ?? line.match(/^\(([^)]+)\)$/)
    if (tag) {
      const type = typeOf(tag[1])
      if (type) { cur = { type, tag: tag[1].trim(), lines: [] }; out.push(cur) }
      continue
    }
    if (!cur) { cur = { type: 'verse', tag: '', lines: [] }; out.push(cur) }
    cur.lines.push(line)
  }
  return out
}

/** "For musicians": chord degrees (I, IV, V...) on the chords; off by default, remembered in this browser. */
const MUSICIAN_KEY = 'remiqora.score.musician'
function readMusician(): boolean {
  try { return localStorage.getItem(MUSICIAN_KEY) === '1' } catch { return false }
}
export const musicianView = ref(readMusician())
watch(musicianView, (on) => {
  try { if (on) localStorage.setItem(MUSICIAN_KEY, '1'); else localStorage.removeItem(MUSICIAN_KEY) } catch { /* private window */ }
})

/** What the MIDI import dialog settles: the two parts, the singer whose octave the vocal part is moved into, the tempo. */
export interface MidiPick {
  vocal: number | null
  ins: number | null
  voice: 'male' | 'female'
  /** Move the vocal part by octaves into the singer's written range. */
  fitOctave: boolean
  tempo: number
}

/** The tempo a library track's params name: a `bpm` number, or "126 BPM" in its style or caption. */
export function trackBpm(params: Record<string, unknown> | null | undefined): number | null {
  if (!params) return null
  const n = Number(params.bpm)
  if (Number.isFinite(n) && n >= 20 && n <= 300) return n
  for (const k of ['style', 'prompt', 'caption', 'tags']) {
    const v = params[k]
    const m = typeof v === 'string' ? v.match(/\b(\d{2,3}(?:\.\d+)?)\s*bpm\b/i) : null
    if (m && +m[1] >= 20 && +m[1] <= 300) return +m[1]
  }
  return null
}
